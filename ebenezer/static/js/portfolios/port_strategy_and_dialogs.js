/**
 * Ebenezer Money Portfolios Strategy Builder & Dialogs (`portfolios/port_strategy_and_dialogs.js`)
 *
 * Manages `#portfolio-strategy-accordion` draft sleeves, `<optgroup>` preset/saved
 * strategy loading, holdings seeding, `#save-strategy-dialog`, and `#portfolio-manage-dialog`
 * (create/rename/delete tracked portfolios).
 *
 * Zero raw hex or hardcoded rgba literals; zero financial math in JavaScript.
 */

(function () {
  "use strict";

  const WC = window.WC;
  const P = WC?.portfolios;
  if (!WC || !P) {
    throw new Error("port_state_and_helpers.js must load before port_strategy_and_dialogs.js");
  }

  const S = P.state;
  const { escapeHtml, currency: fmtCurrency } = WC.fmt;
  const { acctTypeLabel, getOwnerLabels } = WC.domain;
  const PRIMARY_PORTFOLIO_ID = "primary";
  const {
    withGlobalBusy,
    confirmDestructiveAction,
    openAppDialog,
    closeFormDialog,
    showFormError,
    showNotice,
  } = WC.ui;

  let DIALOGS_BOUND = false;

  function normalizeSleeveTrendRuleCode(rawRule, sym) {
    if (sym === "CASH" || sym === "BIL") return "none";
    const r = String(rawRule || "none").trim();
    if (!r || r.toLowerCase() === "none") return "none";
    return r.toUpperCase();
  }

  function resolveEffectiveSleeveDefensiveTicker(sleeve, rule, activeSweep) {
    const rawDef =
      sleeve.raw_defensive_ticker !== undefined
        ? String(sleeve.raw_defensive_ticker || "").trim().toUpperCase()
        : String(sleeve.defensive_ticker || "").trim().toUpperCase();
    if (rule === "none") {
      return rawDef || "CASH";
    }
    if (rawDef && rawDef !== "CASH") {
      return rawDef;
    }
    return activeSweep;
  }

  function computeStrategySleevesSignature(sleeves, state = WC.state.payload) {
    if (!Array.isArray(sleeves) || sleeves.length === 0) return "";
    const activeSweep = P.resolveActiveDefensiveSweepTicker(state);
    const tuples = [];
    for (const s of sleeves) {
      if (!s) continue;
      const sym = String(s.ticker || "").trim().toUpperCase();
      const wtNum = Number(s.target_weight_pct || 0);
      if (!sym || !Number.isFinite(wtNum) || wtNum <= 0) return "";
      const rule = normalizeSleeveTrendRuleCode(s.trend_rule, sym);
      const effDef = resolveEffectiveSleeveDefensiveTicker(s, rule, activeSweep);
      tuples.push([sym, wtNum.toFixed(2), rule, effDef]);
    }
    return tuples.length > 0 ? JSON.stringify(tuples) : "";
  }

  function getAvailablePresetsAndSaved(state = WC.state.payload, pDataOverride = null) {
    const pData = pDataOverride || P.getActivePortfolioData(state);
    const presets =
      pData?.strategy_presets ||
      state?.widgets?.portfolio_vs_alternatives?.strategy_presets ||
      [];
    const savedStrategies =
      pData?.saved_strategies ||
      state?.saved_strategies ||
      state?.widgets?.portfolio_vs_alternatives?.saved_strategies ||
      [];
    return { presets, savedStrategies };
  }

  function resolveSelectedOptionSleeves(optionVal, state = WC.state.payload, pDataOverride = null) {
    const opt = String(optionVal || "").trim();
    if (!opt) return null;
    const { presets, savedStrategies } = getAvailablePresetsAndSaved(state, pDataOverride);
    if (opt.startsWith("saved:")) {
      const id = opt.slice("saved:".length);
      const found = savedStrategies.find((st) => String(st.id) === id);
      return found && Array.isArray(found.sleeves) ? found.sleeves : null;
    }
    if (opt.startsWith("preset:")) {
      const id = opt.slice("preset:".length);
      const found = presets.find((pr) => String(pr.id) === id);
      return found && Array.isArray(found.sleeves) ? found.sleeves : null;
    }
    return null;
  }

  function inferSelectedStrategyOption(state, pData) {
    const { presets, savedStrategies } = getAvailablePresetsAndSaved(state, pData);
    let cand = P.getActivePortfolioStrategySource(state);
    if (cand.startsWith("saved:")) {
      if (!savedStrategies.some((st) => `saved:${st.id}` === cand)) {
        cand = "";
      }
    } else if (cand.startsWith("preset:")) {
      if (!presets.some((pr) => `preset:${pr.id}` === cand)) {
        cand = "";
      }
    } else {
      cand = "";
    }
    if (cand) return cand;

    const draftSig = computeStrategySleevesSignature(S.DRAFT_PORTFOLIO_SLEEVES, state);
    if (!draftSig) return "";
    if (S.SELECTED_STRATEGY_OPTION) {
      const prevSleeves = resolveSelectedOptionSleeves(S.SELECTED_STRATEGY_OPTION, state, pData);
      if (prevSleeves && computeStrategySleevesSignature(prevSleeves, state) === draftSig) {
        return S.SELECTED_STRATEGY_OPTION;
      }
    }
    for (const st of savedStrategies) {
      if (
        Array.isArray(st?.sleeves) &&
        computeStrategySleevesSignature(st.sleeves, state) === draftSig
      ) {
        return `saved:${st.id}`;
      }
    }
    for (const pr of presets) {
      if (
        Array.isArray(pr?.sleeves) &&
        computeStrategySleevesSignature(pr.sleeves, state) === draftSig
      ) {
        return `preset:${pr.id}`;
      }
    }
    return "";
  }

  function reconcileSelectedStrategyOptionAfterDraftEdit() {
    if (!S.SELECTED_STRATEGY_OPTION) return;
    const state = WC.state.payload;
    const optionSleeves = resolveSelectedOptionSleeves(S.SELECTED_STRATEGY_OPTION, state);
    const draftSig = computeStrategySleevesSignature(S.DRAFT_PORTFOLIO_SLEEVES, state);
    const optSig = optionSleeves
      ? computeStrategySleevesSignature(optionSleeves, state)
      : "";
    if (!draftSig || draftSig !== optSig) {
      S.SELECTED_STRATEGY_OPTION = "";
      const selEl = document.getElementById("strategy-selector-select");
      if (selEl && selEl.value !== "") {
        selEl.value = "";
      }
      const delBtn = document.getElementById("btn-delete-saved-strategy");
      if (delBtn) {
        delBtn.disabled = true;
      }
    }
  }

  function syncDraftSleevesFromState(force = false) {
    const state = WC.state.payload;
    if (!state) return;
    const pid = P.resolveActivePortfolioId(state);
    const switchingPortfolio = S.DRAFT_SLEEVES_PORTFOLIO_ID !== pid;
    if (S.IS_STRATEGY_DIRTY && !force && !switchingPortfolio) return;
    const pData = P.getActivePortfolioData(state);
    const src =
      pData.target_sleeves ||
      (pid === "primary" ? state.portfolio_sleeves : []) ||
      [];
    S.DRAFT_PORTFOLIO_SLEEVES = src.map((s) => {
      const sym = String(s.ticker || "").trim().toUpperCase();
      const rawDef =
        s.raw_defensive_ticker !== undefined
          ? String(s.raw_defensive_ticker || "").trim().toUpperCase()
          : "";
      return {
        ticker: sym,
        target_weight_pct: Number(s.target_weight_pct || 0),
        trend_rule: sym === "CASH" || sym === "BIL" ? "none" : String(s.trend_rule || "none"),
        ...(rawDef ? { raw_defensive_ticker: rawDef } : {}),
      };
    });
    S.DRAFT_SLEEVES_PORTFOLIO_ID = pid;
    if (force || switchingPortfolio) {
      S.IS_STRATEGY_DIRTY = false;
      S.SELECTED_STRATEGY_OPTION = "";
      S.STRATEGY_ERROR_MSG = "";
      S.STRATEGY_STATUS_MSG = "";
    }
    S.SELECTED_STRATEGY_OPTION = inferSelectedStrategyOption(state, pData);
  }

  function computeStrategyDraftTotalWeight() {
    return S.DRAFT_PORTFOLIO_SLEEVES.reduce(
      (sum, s) => sum + (Number(s.target_weight_pct) || 0),
      0
    );
  }

  function updateStrategyWeightTotalBadgeDom() {
    const badge = document.getElementById("strategy-weight-total-badge");
    if (!badge) return;
    const total = computeStrategyDraftTotalWeight();
    const ok = Math.abs(total - 100) <= 0.105 && S.DRAFT_PORTFOLIO_SLEEVES.length > 0;
    badge.textContent = `Total target weight: ${total.toFixed(1)}%${
      ok ? " (ready)" : " (must equal 100%)"
    }`;
    badge.className = ok ? "badge-green" : "badge-amber";
  }

  function validateAndNormalizeDraftStrategySleeves() {
    if (
      !Array.isArray(S.DRAFT_PORTFOLIO_SLEEVES) ||
      S.DRAFT_PORTFOLIO_SLEEVES.length === 0
    ) {
      return { error: "Add at least one portfolio sleeve summing to 100%." };
    }
    const [minSleeveWt, maxSleeveWt] = WC.bounds.range("sleeve_weight_pct");
    const cleaned = [];
    let total = 0;
    for (let i = 0; i < S.DRAFT_PORTFOLIO_SLEEVES.length; i += 1) {
      const s = S.DRAFT_PORTFOLIO_SLEEVES[i];
      const sym = String(s.ticker || "").trim().toUpperCase();
      const wt = Number(s.target_weight_pct);
      const rawRule = String(s.trend_rule || "none");
      if (WC.domain.isUnquotableSecurityIdentifier(sym, { allowCash: true })) {
        return { error: `Sleeve ${i + 1} has an invalid ticker symbol.` };
      }
      if (!Number.isFinite(wt) || wt <= minSleeveWt || wt > maxSleeveWt) {
        return {
          error: `Sleeve ${i + 1} (${sym}) weight must be between ${minSleeveWt}% and ${maxSleeveWt}%.`,
        };
      }
      if ((sym === "CASH" || sym === "BIL") && rawRule !== "none") {
        return { error: `Reserve sleeve ${sym} must use Buy & Hold.` };
      }
      const rule = sym === "CASH" || sym === "BIL" ? "none" : rawRule;
      total += wt;
      const sleevePayload = {
        ticker: sym,
        target_weight_pct: wt,
        trend_rule: rule,
      };
      const rawDef = String(s.raw_defensive_ticker || "").trim().toUpperCase();
      if (rawDef && rawDef !== "CASH") {
        sleevePayload.defensive_ticker = rawDef;
      }
      cleaned.push(sleevePayload);
    }
    if (Math.abs(total - 100) > 0.105) {
      return {
        error: `Target sleeve weights must sum to 100.0% (currently ${total.toFixed(1)}%).`,
      };
    }
    return { sleeves: cleaned };
  }

  function seedSleevesFromCurrentHoldings() {
    const state = WC.state.payload;
    if (!state) return;
    const pid = P.resolveActivePortfolioId(state);
    const activeData = P.getActivePortfolioData(state);
    const nwBuckets = state?.widgets?.net_worth_buckets || {};
    const portfolioBucket = (nwBuckets.by_portfolio || {})[pid] || {};
    const openPositions =
      (Array.isArray(activeData.positions) && activeData.positions.length > 0
        ? activeData.positions
        : portfolioBucket.positions) ||
      (pid === "primary" ? nwBuckets.positions : null) ||
      [];

    const isSyntheticOrCusip = (sym) => WC.domain.isUnquotableSecurityIdentifier(sym);

    const rawBacktestable =
      activeData.backtestable_tickers ||
      portfolioBucket.backtestable_tickers ||
      nwBuckets.backtestable_tickers ||
      null;
    const hasBacktestableFilter = Array.isArray(rawBacktestable);
    const backtestableSet = hasBacktestableFilter
      ? new Set(rawBacktestable.map((s) => String(s || "").trim().toUpperCase()))
      : null;

    const totalsByTicker = {};
    const skippedSymbols = new Set();
    openPositions.forEach((pos) => {
      const sym = String(pos.ticker || "").trim().toUpperCase();
      if (isSyntheticOrCusip(sym)) return;
      if (backtestableSet && !backtestableSet.has(sym)) {
        skippedSymbols.add(sym);
        return;
      }
      const mv = Number(pos.market_value || 0);
      const basis = Number(pos.cost_basis_total || 0);
      const sh = Number(pos.shares || 0);
      const val = mv > 0 ? mv : basis > 0 ? basis : sh;
      if (val > 0) {
        totalsByTicker[sym] = (totalsByTicker[sym] || 0) + val;
      }
    });

    let entries = Object.entries(totalsByTicker).filter(([, v]) => Number(v) > 0);
    if (entries.length === 0 && skippedSymbols.size === 0) {
      const invWeights =
        portfolioBucket.invested_weights ||
        (pid === "primary" ? nwBuckets.invested_weights : null) ||
        {};
      entries = Object.entries(invWeights).filter(([sym, w]) => {
        const cleanSym = String(sym || "").trim().toUpperCase();
        if (Number(w) <= 0.001 || isSyntheticOrCusip(cleanSym)) return false;
        if (backtestableSet && !backtestableSet.has(cleanSym)) {
          skippedSymbols.add(cleanSym);
          return false;
        }
        return true;
      });
    }
    if (entries.length === 0) {
      S.STRATEGY_ACCORDION_OPEN = true;
      S.STRATEGY_STATUS_MSG = "";
      S.STRATEGY_ERROR_MSG =
        skippedSymbols.size > 0
          ? `Held symbols (${Array.from(skippedSymbols).join(", ")}) do not have 30+ daily closing bars yet. Download closing prices or enter public ETF equivalents below.`
          : "No open ticker holdings found in your registers yet. Add or import investment shares first.";
      P.rerenderPortfoliosTab();
      showNotice(S.STRATEGY_ERROR_MSG, true);
      return;
    }

    const existingRules = {};
    S.DRAFT_PORTFOLIO_SLEEVES.forEach((s) => {
      const k = String(s.ticker || "").trim().toUpperCase();
      if (k) existingRules[k] = String(s.trend_rule || "none");
    });

    const minStepWt = WC.bounds.min("sleeve_weight_min_step");
    const tot = entries.reduce((s, [, w]) => s + Number(w), 0);
    let running = 0;
    entries.sort((a, b) => Number(b[1]) - Number(a[1]));
    S.DRAFT_PORTFOLIO_SLEEVES = entries.map(([sym, w], idx) => {
      const cleanSym = String(sym).trim().toUpperCase();
      const pct =
        idx === entries.length - 1
          ? Math.max(minStepWt, Number((100 - running).toFixed(2)))
          : Number(((Number(w) / tot) * 100).toFixed(2));
      if (idx < entries.length - 1) running += pct;
      return {
        ticker: cleanSym,
        target_weight_pct: pct,
        trend_rule:
          cleanSym === "CASH" || cleanSym === "BIL"
            ? "none"
            : existingRules[cleanSym] || "none",
      };
    });
    const skippedNote =
      skippedSymbols.size > 0
        ? ` (skipped ${Array.from(skippedSymbols).join(", ")} — fewer than 30 daily closing bars)`
        : "";
    S.IS_STRATEGY_DIRTY = true;
    S.STRATEGY_ACCORDION_OPEN = true;
    S.STRATEGY_ERROR_MSG = "";
    S.STRATEGY_STATUS_MSG = `Seeded ${S.DRAFT_PORTFOLIO_SLEEVES.length} sleeve(s) from current holdings${skippedNote}. Choose any trend rules and click "Save target strategy".`;
    reconcileSelectedStrategyOptionAfterDraftEdit();
    P.rerenderPortfoliosTab();
    showNotice(S.STRATEGY_STATUS_MSG, false);
  }

  function renderStrategyAccordionHtml(state, activeData, activeName) {
    const presets = activeData.strategy_presets || [];
    const savedStrategies = activeData.saved_strategies || state?.saved_strategies || [];

    if (
      (S.SELECTED_STRATEGY_OPTION.startsWith("saved:") &&
        !savedStrategies.some((st) => `saved:${st.id}` === S.SELECTED_STRATEGY_OPTION)) ||
      (S.SELECTED_STRATEGY_OPTION.startsWith("preset:") &&
        !presets.some((pr) => `preset:${pr.id}` === S.SELECTED_STRATEGY_OPTION))
    ) {
      S.SELECTED_STRATEGY_OPTION = "";
    }

    const presetOptionsHtml = presets
      .map((pr) => {
        const val = `preset:${pr.id}`;
        return `<option value="${escapeHtml(val)}" ${
          S.SELECTED_STRATEGY_OPTION === val ? "selected" : ""
        }>${escapeHtml(pr.label)}</option>`;
      })
      .join("");

    const savedOptionsHtml =
      savedStrategies.length > 0
        ? savedStrategies
            .map((st) => {
              const val = `saved:${st.id}`;
              return `<option value="${escapeHtml(val)}" ${
                S.SELECTED_STRATEGY_OPTION === val ? "selected" : ""
              }>${escapeHtml(st.name)}</option>`;
            })
            .join("")
        : `<option value="" disabled>No saved strategies yet</option>`;

    const hasSelectedSaved = S.SELECTED_STRATEGY_OPTION.startsWith("saved:");

    const sleeveRowsHtml = S.DRAFT_PORTFOLIO_SLEEVES.map((sl, idx) => {
      const cleanSym = String(sl.ticker || "").trim().toUpperCase();
      const isReserveSleeve = cleanSym === "CASH" || cleanSym === "BIL";
      const rVal = isReserveSleeve ? "none" : String(sl.trend_rule || "none");
      return `
        <tr>
          <td>
            <input
              type="text"
              class="sleeve-input sleeve-input-ticker"
              data-sleeve-idx="${idx}"
              data-sleeve-field="ticker"
              value="${escapeHtml(sl.ticker)}"
              ${WC.bounds.attrs("ticker")}
              autocorrect="off"
              autocapitalize="characters"
              spellcheck="false"
              placeholder="VTI"
              aria-label="Sleeve ${idx + 1} ticker symbol"
            >
          </td>
          <td class="num-col">
            <input
              type="number"
              class="sleeve-input sleeve-input-weight"
              data-sleeve-idx="${idx}"
              data-sleeve-field="target_weight_pct"
              value="${Number(sl.target_weight_pct || 0)}"
              ${WC.bounds.attrs("sleeve_weight_pct")}
              aria-label="Sleeve ${idx + 1} target weight percent"
            >
          </td>
          <td>
            <select
              class="sleeve-select"
              data-sleeve-idx="${idx}"
              data-sleeve-field="trend_rule"
              aria-label="Sleeve ${idx + 1} trend rule"
              ${isReserveSleeve ? "disabled" : ""}
            >
              <option value="none" ${rVal === "none" ? "selected" : ""}>Buy &amp; Hold</option>
              <option value="MA" ${rVal === "MA" ? "selected" : ""}>50/200-Day Moving Average</option>
              <option value="SMA" ${rVal === "SMA" ? "selected" : ""}>Single Moving Average (SMA)</option>
              <option value="MMA" ${rVal === "MMA" ? "selected" : ""}>Multi-Moving Average (MMA)</option>
            </select>
            <div class="field-hint" data-sleeve-reserve-hint="${idx}" ${
        isReserveSleeve ? "" : "hidden"
      }>Cash and 1–3M T-bill (BIL) reserve sleeves stay Buy &amp; Hold (100% invested).</div>
          </td>
          <td class="row-actions">
            <button type="button" class="btn btn-sm" data-remove-sleeve-idx="${idx}" ${
        S.DRAFT_PORTFOLIO_SLEEVES.length <= 1 ? "disabled" : ""
      }>Remove</button>
          </td>
        </tr>
      `;
    }).join("");

    const draftTotal = computeStrategyDraftTotalWeight();
    const totalOk =
      Math.abs(draftTotal - 100) <= 0.105 && S.DRAFT_PORTFOLIO_SLEEVES.length > 0;
    const accordionOpenAttr = S.STRATEGY_ACCORDION_OPEN || S.IS_STRATEGY_DIRTY ? "open" : "";

    return `
      <details class="eb-accordion" id="portfolio-strategy-accordion" ${accordionOpenAttr}>
        <summary>
          <span>Edit Target Portfolio Strategy &amp; Trend Rules (${escapeHtml(activeName)})${
      S.IS_STRATEGY_DIRTY ? ' <span class="badge-amber">Unsaved edits</span>' : ""
    }</span>
        </summary>
        <div class="eb-accordion-body">
          <div class="sub-card-head">
            <div>
              <p class="field-hint">Assign target weights and per-sleeve trend rules (Buy &amp; Hold default, 50/200-Day Moving Average, Single Moving Average (SMA), or Multi-Moving Average (MMA)). Selecting a built-in template or saved strategy loads it immediately into the editor.</p>
            </div>
            <div class="button-row">
              <label for="strategy-selector-select" class="field-hint">Load strategy:</label>
              <select id="strategy-selector-select" data-action="select-strategy-template-or-saved">
                <option value="" ${S.SELECTED_STRATEGY_OPTION === "" ? "selected" : ""}>Custom sleeves</option>
                <optgroup label="Built-in Templates">${presetOptionsHtml}</optgroup>
                <optgroup label="Saved Strategies">${savedOptionsHtml}</optgroup>
              </select>
              <button type="button" class="btn btn-sm" id="btn-delete-saved-strategy" data-delete-saved-strategy="true" ${
                hasSelectedSaved ? "" : "disabled"
              }>Delete saved</button>
              <button type="button" class="btn btn-sm" id="btn-seed-strategy-holdings" data-seed-strategy-holdings="true">Seed from current holdings</button>
              <button type="button" class="btn btn-sm" data-open-guides-track="diversification_bonds_and_trend_rules">Browse guides →</button>
            </div>
          </div>

          <details class="trend-guide-details" id="portfolio-trend-guide">
            <summary>How trend rules work (Buy &amp; Hold, 50/200-Day Moving Average, Single Moving Average, and Multi-Moving Average)</summary>
            <div class="trend-guide-body">
              <p>Severe bear markets hurt most when you are withdrawing cash to pay bills, because selling shares after a steep drop permanently shrinks the shares left to recover. Each portfolio sleeve can stay invested full-time or follow an end-of-day trend rule that moves to cash/T-bills during sustained downturns and re-enters on the next trading day's open (t + 1):</p>
              <ul class="trend-guide-list">
                <li><strong>Buy &amp; Hold (Default):</strong> Stays 100% invested in the sleeve's target weight through every market cycle with zero trend trades.</li>
                <li><strong>50/200-Day Moving Average:</strong> Compares the asset's 50-day (~2.5-month) price moving average against its 200-day (~10-month) price moving average, paired with a 15% trailing stop-loss.</li>
                <li><strong>Single Moving Average (SMA):</strong> Compares the asset's 250-day (~1-year) smoothed annualized return against the 250-day Treasury bill yield, paired with a 15% trailing stop-loss.</li>
                <li><strong>Multi-Moving Average (MMA):</strong> Splits the sleeve into 3 equal 1/3 bands tracked across fast (~3-month, 63d–69d), medium (~6-month, 118d–128d), and slow (~1-year, 242d–278d) annualized return windows compared against the 120-day Treasury bill yield, with per-band trailing stop-loss protection.</li>
              </ul>
            </div>
          </details>

          <div id="strategy-inline-error" class="dialog-error-banner" role="alert" ${
            S.STRATEGY_ERROR_MSG ? "" : "hidden"
          }>${escapeHtml(S.STRATEGY_ERROR_MSG)}</div>
          <div id="strategy-inline-status" class="inline-status-note" role="status" ${
            S.STRATEGY_STATUS_MSG ? "" : "hidden"
          }>${escapeHtml(S.STRATEGY_STATUS_MSG)}</div>

          <div tabindex="0" role="region" aria-label="Target portfolio sleeves" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Ticker</th>
                  <th class="num-col">Target %</th>
                  <th>Trend Rule</th>
                  <th></th>
                </tr>
              </thead>
              <tbody id="strategy-sleeves-tbody">${sleeveRowsHtml}</tbody>
            </table>
          </div>

          <div class="account-detail-head">
            <div class="button-row">
              <button type="button" class="btn btn-sm" id="btn-add-strategy-sleeve" data-add-strategy-sleeve="true">Add ticker sleeve</button>
              <span id="strategy-weight-total-badge" class="${totalOk ? "badge-green" : "badge-amber"}">Total target weight: ${draftTotal.toFixed(
      1
    )}%${totalOk ? " (ready)" : " (must equal 100%)"}</span>
            </div>
            <div class="button-row">
              <button type="button" class="btn btn-sm" id="btn-open-save-strategy" data-open-save-strategy="true">Save Strategy…</button>
              <button type="button" class="btn btn-primary btn-sm" id="btn-save-portfolio-strategy" data-save-portfolio-strategy="true">Save target strategy</button>
            </div>
          </div>
        </div>
      </details>
    `;
  }

  function mapLoadedSleeves(rawSleeves) {
    return rawSleeves.map((s) => {
      const sym = String(s.ticker || "").trim().toUpperCase();
      const rawDef =
        s.raw_defensive_ticker !== undefined
          ? String(s.raw_defensive_ticker || "").trim().toUpperCase()
          : s.defensive_ticker
          ? String(s.defensive_ticker).trim().toUpperCase()
          : "";
      return {
        ticker: sym,
        target_weight_pct: Number(s.target_weight_pct || 0),
        trend_rule: sym === "CASH" || sym === "BIL" ? "none" : String(s.trend_rule || "none"),
        ...(rawDef ? { raw_defensive_ticker: rawDef } : {}),
      };
    });
  }

  function handleStrategySelectChange(rawVal) {
    const val = String(rawVal || "");
    const state = WC.state.payload;
    const storedSource = P.getActivePortfolioStrategySource(state);
    S.SELECTED_STRATEGY_OPTION = val;
    S.STRATEGY_ACCORDION_OPEN = true;
    if (!val) {
      if (storedSource !== "") {
        S.IS_STRATEGY_DIRTY = true;
      }
      P.rerenderPortfoliosTab();
      return;
    }
    const activeData = P.getActivePortfolioData(state);
    if (val.startsWith("preset:")) {
      const presetId = val.slice("preset:".length);
      const found = (activeData.strategy_presets || []).find(
        (p) => String(p.id) === presetId
      );
      if (found && Array.isArray(found.sleeves)) {
        S.DRAFT_PORTFOLIO_SLEEVES = mapLoadedSleeves(found.sleeves);
        S.IS_STRATEGY_DIRTY = true;
        S.STRATEGY_ERROR_MSG = "";
        S.STRATEGY_STATUS_MSG = `Loaded "${found.label}" into editor. Click "Save target strategy" to apply.`;
        P.rerenderPortfoliosTab();
        showNotice(S.STRATEGY_STATUS_MSG, false);
      }
    } else if (val.startsWith("saved:")) {
      const savedId = val.slice("saved:".length);
      const savedList =
        activeData.saved_strategies || WC.state.payload?.saved_strategies || [];
      const found = savedList.find((st) => String(st.id) === savedId);
      if (found && Array.isArray(found.sleeves)) {
        S.DRAFT_PORTFOLIO_SLEEVES = mapLoadedSleeves(found.sleeves);
        S.IS_STRATEGY_DIRTY = true;
        S.STRATEGY_ERROR_MSG = "";
        S.STRATEGY_STATUS_MSG = `Loaded saved strategy "${found.name}" into editor. Click "Save target strategy" to apply.`;
        P.rerenderPortfoliosTab();
        showNotice(S.STRATEGY_STATUS_MSG, false);
      }
    }
  }

  async function deleteSelectedSavedStrategy() {
    if (!S.SELECTED_STRATEGY_OPTION.startsWith("saved:")) return;
    const savedId = S.SELECTED_STRATEGY_OPTION.slice("saved:".length);
    const activeData = P.getActivePortfolioData(WC.state.payload);
    const savedList =
      activeData.saved_strategies || WC.state.payload?.saved_strategies || [];
    const found = savedList.find((st) => String(st.id) === savedId);
    if (!found) return;
    const ok = await confirmDestructiveAction({
      title: "Delete saved strategy",
      message: `Delete saved strategy "${found.name}"? Your active target portfolio will stay unchanged.`,
      confirmLabel: "Delete strategy",
    });
    if (!ok) return;
    await withGlobalBusy(`Deleting saved strategy "${found.name}"…`, async () => {
      await WC.api.request(`/api/saved-strategies/${encodeURIComponent(found.id)}`, {
        method: "DELETE",
      });
      S.SELECTED_STRATEGY_OPTION = "";
      S.STRATEGY_ACCORDION_OPEN = true;
      S.STRATEGY_ERROR_MSG = "";
      S.STRATEGY_STATUS_MSG = `Deleted saved strategy "${found.name}".`;
      await WC.api.refreshDashboard({ resetDirtyForms: false });
      P.rerenderPortfoliosTab();
      showNotice(S.STRATEGY_STATUS_MSG, false);
    });
  }

  async function saveActivePortfolioStrategy() {
    const check = validateAndNormalizeDraftStrategySleeves();
    if (check.error) {
      S.STRATEGY_ACCORDION_OPEN = true;
      S.STRATEGY_STATUS_MSG = "";
      S.STRATEGY_ERROR_MSG = check.error;
      P.rerenderPortfoliosTab();
      showNotice(check.error, true);
      return;
    }
    const pid = P.resolveActivePortfolioId(WC.state.payload);
    const meta =
      P.getTrackedPortfoliosList(WC.state.payload).find((p) => String(p.id) === pid) || {};
    const activeData = P.getActivePortfolioData(WC.state.payload);
    const expVer = meta.version ?? activeData?.version;
    const strategyBody = {
      sleeves: check.sleeves,
      strategy_source: S.SELECTED_STRATEGY_OPTION || "",
    };
    if (expVer !== undefined && expVer !== null && Number.isFinite(Number(expVer))) {
      strategyBody.expected_version = Number(expVer);
    }
    try {
      await withGlobalBusy(
        "Saving target portfolio strategy & running backtest…",
        async () => {
          await WC.api.request(`/api/portfolios/${encodeURIComponent(pid)}/strategy`, {
            method: "PUT",
            body: JSON.stringify(strategyBody),
          });
          S.IS_STRATEGY_DIRTY = false;
          S.BACKTEST_WINDOW_DATA = null;
          S.STRATEGY_ERROR_MSG = "";
          S.STRATEGY_STATUS_MSG =
            "Saved target portfolio strategy and recalculated signals & backtest.";
          await WC.api.refreshDashboard({ resetDirtyForms: false });
          syncDraftSleevesFromState(true);
          P.rerenderPortfoliosTab();
          showNotice(S.STRATEGY_STATUS_MSG, false);
          if (S.CUSTOM_ZOOM_WINDOW) {
            await P.fetchBacktestWindow(
              pid,
              S.CUSTOM_ZOOM_WINDOW.start,
              S.CUSTOM_ZOOM_WINDOW.end
            );
          } else if (S.ACTIVE_TIMEFRAME !== "max") {
            const refreshedActiveData = P.getActivePortfolioData(WC.state.payload);
            const endIso =
              refreshedActiveData?.sample_basis_badge?.end_date || WC.fmt.todayIsoLocal();
            const win = P.computeRangeWindowDates(S.ACTIVE_TIMEFRAME, endIso);
            await P.fetchBacktestWindow(pid, win.start, win.end);
          }
        }
      );
    } catch (err) {
      const msg = (err && (err.userMessage || err.message)) || String(err);
      S.STRATEGY_ACCORDION_OPEN = true;
      S.STRATEGY_STATUS_MSG = "";
      S.STRATEGY_ERROR_MSG = msg;
      if (err && err.status === 409) {
        await WC.api.refreshDashboard({ resetDirtyForms: false });
      }
      P.rerenderPortfoliosTab();
      showNotice(msg, true);
    }
  }

  function openNewPortfolioDialog() {
    const pid = P.resolveActivePortfolioId(WC.state.payload);
    openAppDialog("portfolio-manage-dialog", {
      mode: "create",
      portfolio_id: "",
      expected_version: "",
      name: "",
      clone_from_portfolio_id: pid,
    });
  }

  function openRenamePortfolioDialog(targetPid) {
    const cleanTarget = String(targetPid || "").trim();
    const activePid = P.resolveActivePortfolioId(WC.state.payload);
    const pid = cleanTarget || activePid;
    const meta =
      P.getTrackedPortfoliosList(WC.state.payload).find((p) => String(p.id) === pid) || {};
    const portDataMap = P.getPortfoliosDataMap(WC.state.payload);
    const targetData =
      portDataMap[pid] || (pid === activePid ? P.getActivePortfolioData(WC.state.payload) : {});
    openAppDialog("portfolio-manage-dialog", {
      mode: "rename",
      portfolio_id: pid,
      expected_version: String(meta.version ?? targetData.version ?? 1),
      name: String(meta.name || targetData.name || ""),
      clone_from_portfolio_id: "",
    });
  }

  async function deleteActiveTrackedPortfolio() {
    const pid = P.resolveActivePortfolioId(WC.state.payload);
    const meta =
      P.getTrackedPortfoliosList(WC.state.payload).find((p) => String(p.id) === pid) || {};
    if (pid === "primary" || meta.is_primary) {
      showNotice("The Primary Portfolio cannot be deleted.", true);
      return;
    }
    const pname = String(meta.name || pid);
    const ok = await confirmDestructiveAction({
      title: `Delete "${pname}"?`,
      message: `Delete tracked portfolio "${pname}"? Any assigned investment accounts will move back to Primary Portfolio.`,
      confirmLabel: "Delete portfolio",
    });
    if (!ok) return;
    const ver = meta.version ?? 1;
    await withGlobalBusy(`Deleting portfolio "${pname}"…`, async () => {
      try {
        await WC.api.request(
          `/api/portfolios/${encodeURIComponent(pid)}?expected_version=${encodeURIComponent(
            ver
          )}`,
          { method: "DELETE" }
        );
        S.ACTIVE_PORTFOLIO_ID = "primary";
        S.ACTIVE_TIMEFRAME = "max";
        S.CUSTOM_ZOOM_WINDOW = null;
        S.BACKTEST_WINDOW_DATA = null;
        S.IS_STRATEGY_DIRTY = false;
        await WC.api.refreshDashboard({ resetDirtyForms: true });
        syncDraftSleevesFromState(true);
        showNotice(`Deleted portfolio "${pname}".`, false);
      } catch (err) {
        const msg = (err && (err.userMessage || err.message)) || String(err);
        showNotice(msg, true);
        if (err && err.status === 409) {
          await WC.api.refreshDashboard({ resetDirtyForms: true });
        }
      }
    });
  }

  function renderPortfolioManageAccountsChecklist(mode, pid, meta) {
    const hintEl = document.getElementById("portfolio-manage-accounts-hint");
    const listEl = document.getElementById("portfolio-manage-accounts-list");
    if (!listEl) return;

    const state = WC.state.payload || {};
    const allAccounts = state?.widgets?.account_registers?.accounts || [];
    const trackedList = P.getTrackedPortfoliosList(state);
    const portfolioNameById = new Map([[PRIMARY_PORTFOLIO_ID, "Primary Portfolio"]]);
    for (const p of trackedList) {
      portfolioNameById.set(String(p.id), String(p.name || p.id));
    }

    const isEdit = mode === "rename";
    const isPrimary =
      isEdit && (String(pid) === PRIMARY_PORTFOLIO_ID || Boolean(meta?.is_primary));

    const assignedIds = allAccounts
      .filter((a) => a && String(a.portfolio_id || PRIMARY_PORTFOLIO_ID) === String(pid))
      .map((a) => String(a.id));
    const eligible = WC.ui.filterDialogAccounts(
      { policy: "preserve_historical_edit", accountFilter: "investment" },
      {
        state,
        isHistoricalEdit: isEdit && !isPrimary,
        preservedAccountIds: assignedIds,
      }
    );

    if (hintEl) {
      if (eligible.length === 0) {
        hintEl.textContent =
          "No investment accounts added yet. Add a brokerage, IRA, 401(k), or HSA on the Accounts tab, then assign it here.";
      } else if (!isEdit) {
        hintEl.textContent =
          "Check any investment accounts to include in this new portfolio. Checked accounts move here from their current portfolio when you create it.";
      } else if (isPrimary) {
        hintEl.textContent =
          "Every investment account belongs to a portfolio, so accounts already in Primary Portfolio stay checked here. To move one out, edit or create another portfolio and check it there; check any account below to move it back to Primary Portfolio.";
      } else {
        hintEl.textContent =
          "Check accounts to include in this portfolio. Unchecking an account moves it back to Primary Portfolio.";
      }
    }

    listEl.hidden = eligible.length === 0;
    if (eligible.length === 0) {
      listEl.innerHTML = "";
      return;
    }

    listEl.innerHTML = eligible
      .map((a) => {
        const curPortId = String(a.portfolio_id || PRIMARY_PORTFOLIO_ID);
        const curPortName =
          portfolioNameById.get(curPortId) ||
          (curPortId === PRIMARY_PORTFOLIO_ID ? "Primary Portfolio" : curPortId);
        const inThis = isEdit && curPortId === String(pid);
        const isChecked = inThis;
        const isDisabled = isPrimary && inThis;
        const closedBadgeHtml = a.is_closed
          ? '<span class="badge-muted">Hidden</span>'
          : "";
        const otherBadgeHtml = !inThis
          ? `<span class="badge-muted">In ${escapeHtml(curPortName)}</span>`
          : "";
        return `
          <label class="checkbox-row portfolio-account-check-row${
            isDisabled ? " is-locked" : ""
          }">
            <input type="checkbox" data-portfolio-account-id="${Number(a.id)}"${
          isChecked ? " checked" : ""
        }${isDisabled ? " disabled" : ""}>
            <span class="portfolio-account-check-body">
              <span class="portfolio-account-check-title">${escapeHtml(
                a.name || `Account ${a.id}`
              )}</span>
              <span class="portfolio-account-check-meta">
                <span>${escapeHtml(acctTypeLabel(a.account_type))}</span>
                <span>${escapeHtml(P.ownerLabelFor(a.owner))}</span>
                <span>${fmtCurrency(a.total_balance ?? 0)}</span>
                ${closedBadgeHtml}
                ${otherBadgeHtml}
              </span>
            </span>
          </label>
        `;
      })
      .join("");
  }

  function registerAndBindPortfolioDialogs() {
    WC.registerDialogDefaults("portfolio-manage-dialog", {
      mode: "create",
      portfolio_id: "",
      expected_version: "",
      name: "",
      clone_from_portfolio_id: "",
    });

    WC.registerDialogHook("portfolio-manage-dialog", {
      afterOverrides(dialog, overrides) {
        const mode = String(overrides?.mode || "create");
        const isRename = mode === "rename";
        const pid = String(overrides?.portfolio_id || "");
        const meta =
          P.getTrackedPortfoliosList(WC.state.payload).find(
            (p) => String(p.id) === pid
          ) || {};
        const titleEl = document.getElementById("portfolio-manage-dialog-title");
        const submitBtn = document.getElementById("btn-submit-portfolio-manage");
        const cloneWrap = document.getElementById("portfolio-manage-clone-wrap");
        const cloneSel = document.getElementById("portfolio-manage-clone-select");
        if (titleEl) {
          titleEl.textContent = isRename
            ? "Edit Tracked Portfolio"
            : "New Tracked Portfolio";
        }
        if (submitBtn) {
          submitBtn.textContent = isRename ? "Save changes" : "Create portfolio";
        }
        if (cloneWrap) {
          cloneWrap.hidden = isRename;
        }
        if (cloneSel && !isRename) {
          const list = P.getTrackedPortfoliosList(WC.state.payload);
          cloneSel.innerHTML = [`<option value="">Start from default strategy</option>`]
            .concat(
              list.map(
                (p) =>
                  `<option value="${escapeHtml(p.id)}" ${
                    String(p.id) === String(overrides?.clone_from_portfolio_id || "")
                      ? "selected"
                      : ""
                  }>Copy from ${escapeHtml(p.name || p.id)}</option>`
              )
            )
            .join("");
        }
        renderPortfolioManageAccountsChecklist(mode, pid, meta);
      },
    });

    if (DIALOGS_BOUND) return;
    DIALOGS_BOUND = true;

    const portfolioManageForm = document.getElementById("portfolio-manage-form");
    if (portfolioManageForm) {
      portfolioManageForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        const mode = String(
          document.getElementById("portfolio-manage-mode")?.value || "create"
        );
        const pid = String(
          document.getElementById("portfolio-manage-id")?.value || ""
        ).trim();
        const expVerRaw = String(
          document.getElementById("portfolio-manage-version")?.value || ""
        ).trim();
        const name = String(
          document.getElementById("portfolio-manage-name-input")?.value || ""
        ).trim();
        if (!name) {
          showFormError(portfolioManageForm, "Enter a portfolio name.");
          return;
        }

        const acctCheckboxes = Array.from(
          portfolioManageForm.querySelectorAll("input[data-portfolio-account-id]")
        );
        const selectedAccountIds = acctCheckboxes
          .filter((cb) => cb.checked)
          .map((cb) => Number(cb.getAttribute("data-portfolio-account-id")))
          .filter((id) => Number.isInteger(id) && id > 0);

        if (mode === "rename" && pid) {
          await withGlobalBusy(`Saving portfolio "${name}"…`, async () => {
            try {
              const body = { name };
              if (expVerRaw) body.expected_version = Number(expVerRaw);
              if (acctCheckboxes.length > 0) {
                body.account_ids = selectedAccountIds;
              }
              await WC.api.request(`/api/portfolios/${encodeURIComponent(pid)}`, {
                method: "PATCH",
                body: JSON.stringify(body),
              });
              closeFormDialog(portfolioManageForm);
              await WC.api.refreshDashboard({ resetDirtyForms: true });
              showNotice(`Saved portfolio "${name}".`, false);
            } catch (err) {
              const msg = (err && (err.userMessage || err.message)) || String(err);
              showFormError(portfolioManageForm, msg);
              if (err && err.status === 409) {
                await WC.api.refreshDashboard({ resetDirtyForms: true });
                const refreshedMeta = P.getTrackedPortfoliosList(WC.state.payload).find(
                  (p) => String(p.id) === String(pid)
                );
                const verInp = document.getElementById("portfolio-manage-version");
                if (refreshedMeta && verInp) {
                  verInp.value = String(refreshedMeta.version ?? 1);
                }
              }
            }
          });
        } else {
          const cloneId = String(
            document.getElementById("portfolio-manage-clone-select")?.value || ""
          ).trim();
          await withGlobalBusy(`Creating portfolio "${name}"…`, async () => {
            try {
              const reqBody = {
                name,
                clone_from_portfolio_id: cloneId || null,
              };
              if (acctCheckboxes.length > 0) {
                reqBody.account_ids = selectedAccountIds;
              }
              const created = await WC.api.request("/api/portfolios", {
                method: "POST",
                body: JSON.stringify(reqBody),
              });
              if (created && created.id) {
                S.ACTIVE_PORTFOLIO_ID = String(created.id);
              }
              S.ACTIVE_TIMEFRAME = "max";
              S.CUSTOM_ZOOM_WINDOW = null;
              S.BACKTEST_WINDOW_DATA = null;
              S.IS_STRATEGY_DIRTY = false;
              closeFormDialog(portfolioManageForm);
              await WC.api.refreshDashboard({ resetDirtyForms: true });
              syncDraftSleevesFromState(true);
              showNotice(`Created portfolio "${created?.name || name}".`, false);
            } catch (err) {
              const msg = (err && (err.userMessage || err.message)) || String(err);
              showFormError(portfolioManageForm, msg);
              if (err && err.status === 409) {
                await WC.api.refreshDashboard({ resetDirtyForms: true });
              }
            }
          });
        }
      });
    }

    const saveStrategyForm = document.getElementById("save-strategy-form");
    if (saveStrategyForm) {
      saveStrategyForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        const nameInput = document.getElementById("save-strategy-name-input");
        const stratName = String(nameInput?.value || "").trim();
        if (!stratName) {
          showFormError(saveStrategyForm, "Enter a name for this saved strategy.");
          return;
        }
        const check = validateAndNormalizeDraftStrategySleeves();
        if (check.error) {
          showFormError(saveStrategyForm, check.error);
          return;
        }
        try {
          await withGlobalBusy(`Saving strategy "${stratName}"…`, async () => {
            const created = await WC.api.request("/api/saved-strategies", {
              method: "POST",
              body: JSON.stringify({
                name: stratName,
                sleeves: check.sleeves,
              }),
            });
            if (created && created.id) {
              S.SELECTED_STRATEGY_OPTION = `saved:${created.id}`;
            }
            S.STRATEGY_ACCORDION_OPEN = true;
            S.STRATEGY_ERROR_MSG = "";
            S.STRATEGY_STATUS_MSG = `Saved strategy "${created?.name || stratName}".`;
            closeFormDialog(saveStrategyForm);
            await WC.api.refreshDashboard({ resetDirtyForms: false });
            P.rerenderPortfoliosTab();
            showNotice(S.STRATEGY_STATUS_MSG, false);
          });
        } catch (err) {
          showFormError(
            saveStrategyForm,
            (err && (err.userMessage || err.message)) || String(err)
          );
        }
      });
    }
  }

  Object.assign(P, {
    computeStrategySleevesSignature,
    reconcileSelectedStrategyOptionAfterDraftEdit,
    syncDraftSleevesFromState,
    computeStrategyDraftTotalWeight,
    updateStrategyWeightTotalBadgeDom,
    validateAndNormalizeDraftStrategySleeves,
    seedSleevesFromCurrentHoldings,
    renderStrategyAccordionHtml,
    handleStrategySelectChange,
    deleteSelectedSavedStrategy,
    saveActivePortfolioStrategy,
    openNewPortfolioDialog,
    openRenamePortfolioDialog,
    deleteActiveTrackedPortfolio,
    registerAndBindPortfolioDialogs,
  });
})();
