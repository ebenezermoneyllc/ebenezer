/**
 * Ebenezer Money Projections Decumulation, Scorecard, CapEx & Grid (`projections/proj_decumulation_and_capex.js`)
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before projections modules");
  }

  const P = (WC.projections = WC.projections || {});
  const {
    escapeHtml,
    escapePlotlyText,
    currency: fmtCurrency,
    signedCurrency: fmtSignedCurrency,
    pct: fmtPct,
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
    initPopovers,
    renderWidgetCard,
    renderTaxAssumptionsPanel,
  } = WC.ui;
  const { getOwnerLabels } = WC.domain;
  const { buildCleanLogCurrencyAxis, resolveLogFloorDollars } = WC.charts;
  const S = P.state;

  function formatSignedPpDelta(delta) {
    const n = Number(delta);
    if (!Number.isFinite(n)) return null;
    if (Math.abs(n) < 0.05) return "0.0 pp";
    return `${n > 0 ? "+" : "-"}${Math.abs(n).toFixed(1)} pp`;
  }

  function computeSorrBaselineDeltas(sc, baselineSorr) {
    if (!sc || !baselineSorr || sc.id === "none") return null;
    const scSurv = Number(sc.survival_rate_pct);
    const baseSurv = Number(baselineSorr.survival_rate_pct);
    const scP10 = Number(sc.p10_terminal_wealth);
    const baseP10 = Number(baselineSorr.p10_terminal_wealth);
    const scMed = Number(sc.median_terminal_wealth);
    const baseMed = Number(baselineSorr.median_terminal_wealth);
    if (
      !Number.isFinite(scSurv) ||
      !Number.isFinite(baseSurv) ||
      !Number.isFinite(scP10) ||
      !Number.isFinite(baseP10) ||
      !Number.isFinite(scMed) ||
      !Number.isFinite(baseMed)
    ) {
      return null;
    }
    const survivalDeltaPp = scSurv - baseSurv;
    const p10Delta = Math.round(scP10) - Math.round(baseP10);
    const medianDelta = Math.round(scMed) - Math.round(baseMed);
    return {
      survivalDeltaPp,
      p10Delta,
      medianDelta,
      survivalText: formatSignedPpDelta(survivalDeltaPp),
      p10Text: fmtSignedCurrency(p10Delta),
      medianText: fmtSignedCurrency(medianDelta),
    };
  }

  function renderScorecardSpendingPopoverHtml(view) {
    const sum = view.summary || {};
    const cf = view.cashFlow || {};
    const tfi = view.timeToFi || {};

    const bigReserve = Math.max(0, Number(cf.amortized_capex_annual || 0));
    const committedLoanTransfers = Math.max(
      0,
      Number(cf.debt_service_12m?.committed_loan_transfers_12m || 0)
    );
    const overviewTotal =
      Number(cf.true_normalized_annual_run_rate || 0) + committedLoanTransfers;
    const tfiSpend = Number(tfi.annual_spending ?? cf.true_normalized_annual_run_rate ?? 0);

    const trajArr = Array.isArray(view.trajectory) ? view.trajectory : [];
    const retYearsSet =
      Array.isArray(view.retirementYears) && view.retirementYears.length > 0
        ? new Set(view.retirementYears.map(Number))
        : null;
    const retRows = retYearsSet
      ? trajArr.filter((r) => retYearsSet.has(Number(r.year)))
      : view.retirementStartYear !== null && view.retirementStartYear !== undefined
      ? trajArr.filter((r) => Number(r.year) >= Number(view.retirementStartYear))
      : trajArr;

    const dueYearsCount = retRows.filter(
      (r) => Number(r.capex_outflow || 0) > 0.5 || Number(r.qcd_outflow || 0) > 0.5
    ).length;

    const targetMed = Number(sum.opt_annual_spend_median || 0);
    let medRow = null;
    let bestMedDiff = Infinity;
    let bestMedClean = false;
    for (const r of retRows) {
      const sp = Math.max(0, Number(r.actual_spend || 0));
      const diff = Math.abs(sp - targetMed);
      const isClean =
        Number(r.capex_outflow || 0) <= 0.5 && Number(r.qcd_outflow || 0) <= 0.5;
      if (
        medRow === null ||
        diff < bestMedDiff - 0.5 ||
        (Math.abs(diff - bestMedDiff) <= 0.5 && isClean && !bestMedClean)
      ) {
        medRow = r;
        bestMedDiff = diff;
        bestMedClean = isClean;
      }
    }

    let maxRow = null;
    for (const r of retRows) {
      if (maxRow === null) {
        maxRow = r;
        continue;
      }
      const rSp = Math.max(0, Number(r.actual_spend || 0));
      const mSp = Math.max(0, Number(maxRow.actual_spend || 0));
      const rExtra = Number(r.capex_outflow || 0) + Number(r.qcd_outflow || 0);
      const mExtra = Number(maxRow.capex_outflow || 0) + Number(maxRow.qcd_outflow || 0);
      if (rSp > mSp + 0.5 || (Math.abs(rSp - mSp) <= 0.5 && rExtra > mExtra)) {
        maxRow = r;
      }
    }

    const rowBreakdown = (r) => {
      const total = Math.max(0, Number(r.actual_spend || 0));
      const capexOut = Math.max(0, Number(r.capex_outflow || 0));
      const qcdOut = Math.max(0, Number(r.qcd_outflow || 0));
      const baseSpend = Math.max(0, total - capexOut - qcdOut);
      const events = Array.isArray(r.capex_events) ? r.capex_events : [];
      return { year: r.year, baseSpend, capexOut, qcdOut, total, events };
    };

    const buildYearRowsHtml = (b, totalLabel) => {
      const lines = [
        `<div class="app-freshness-row"><span>Base retirement living</span><strong>${fmtCurrency(
          b.baseSpend
        )}/yr</strong></div>`,
      ];
      if (b.capexOut > 0.5) {
        lines.push(
          `<div class="app-freshness-row"><span>Scheduled due-year purchases</span><strong>${fmtCurrency(
            b.capexOut
          )}</strong></div>`
        );
      }
      if (b.qcdOut > 0.5) {
        lines.push(
          `<div class="app-freshness-row"><span>Scheduled QCD</span><strong>${fmtCurrency(
            b.qcdOut
          )}</strong></div>`
        );
      }
      lines.push(
        `<div class="app-freshness-row"><span>${escapeHtml(
          totalLabel
        )}</span><strong>${fmtCurrency(b.total)}/yr</strong></div>`
      );
      return lines.join("");
    };

    let medSectionHtml = "";
    if (medRow) {
      const mb = rowBreakdown(medRow);
      medSectionHtml = `
        <p style="margin-top:0.45rem;"><strong>Typical retirement year (${escapeHtml(
          String(mb.year)
        )}):</strong></p>
        <div class="app-freshness-list">${buildYearRowsHtml(
          mb,
          `Total annual spending (${mb.year})`
        )}</div>
      `;
    }

    let maxSectionHtml = "";
    if (maxRow) {
      const xb = rowBreakdown(maxRow);
      const showPeak =
        xb.capexOut > 0.5 ||
        xb.qcdOut > 0.5 ||
        Math.round(Number(sum.opt_annual_spend_max || 0)) >
          Math.round(Number(sum.opt_annual_spend_median || 0));
      if (showPeak && (!medRow || Number(xb.year) !== Number(medRow.year))) {
        const eventsNoteHtml =
          xb.events.length > 0
            ? `<p class="field-hint" style="margin-top:0.3rem;">Scheduled items in ${escapeHtml(
                String(xb.year)
              )}: ${xb.events.map((ev) => escapeHtml(String(ev))).join(" · ")}</p>`
            : "";
        maxSectionHtml = `
          <p style="margin-top:0.45rem;"><strong>Peak retirement spending year (${escapeHtml(
            String(xb.year)
          )}):</strong></p>
          <div class="app-freshness-list">${buildYearRowsHtml(
            xb,
            `Peak annual spending (${xb.year})`
          )}</div>
          ${eventsNoteHtml}
        `;
      } else if (xb.events.length > 0) {
        maxSectionHtml = `<p class="field-hint" style="margin-top:0.3rem;">Scheduled items in ${escapeHtml(
          String(xb.year)
        )}: ${xb.events.map((ev) => escapeHtml(String(ev))).join(" · ")}</p>`;
      }
    }

    const modeDollarNote = view.isNominal
      ? " (Overview &amp; Time-to-FI figures shown in Today's Real $; Scorecard rows reflect Future Nominal $ inflation)"
      : "";

    return `
      <div
        id="scorecard-spending-popover"
        popover="auto"
        class="eb-popover"
        role="dialog"
        aria-label="Annual retirement spending breakdown"
      >
        <strong>How Annual Retirement Spending Is Modeled</strong>
        <p style="margin-top:0.35rem;">
          <strong>Overview</strong> reports <strong>${fmtCurrency(
            overviewTotal
          )}/yr</strong> (Normalized annual outflows including any committed loan payments).
          <strong>Time-to-FI</strong> models <strong>${fmtCurrency(
            tfiSpend
          )}/yr</strong>, keeping the <strong>${fmtCurrency(
      bigReserve
    )}/yr</strong> annualized big-purchases reserve while removing temporary loans.
          This <strong>Retirement Scorecard</strong> removes that annualized reserve from ordinary years and instead schedules exact due-year purchases across <strong>${dueYearsCount}</strong> retirement year${
      dueYearsCount === 1 ? "" : "s"
    }${modeDollarNote}.
        </p>
        ${medSectionHtml}
        ${maxSectionHtml}
      </div>
    `;
  }

  function resolveProjectionRetirementTimeline({ dec, state, baseYear, coneStartYear }) {
    const prof = state?.user_profile || {};
    const ctx = dec?.two_person_context || {};
    const solvedPlan =
      dec?.solved_retirement_plan ||
      state?.widgets?.lifecycle_telemetry?.solved_retirement_plan ||
      state?.solved_retirement_plan ||
      null;
    const isSolvedPlanActive = Boolean(solvedPlan && solvedPlan.active);
    const isSolveAge = Boolean(isSolvedPlanActive && solvedPlan.mode === "solve_age");
    const hasPartner = WC.isJointPartnerActive(
      String(prof.filing_status || "married_filing_jointly").trim().toLowerCase(),
      Boolean(ctx.has_partner ?? prof.has_partner)
    );
    const p1AgeNow = Number(ctx.person_1_age ?? prof.age ?? 48);
    const p2AgeNow = Number(ctx.person_2_age ?? prof.spouse_age ?? p1AgeNow);
    const effRetAge1 = Number(
      isSolveAge && solvedPlan.solved_retirement_age != null
        ? solvedPlan.solved_retirement_age
        : prof.retirement_age ?? 65
    );
    const effRetAge2 = Number(
      isSolveAge && solvedPlan.solved_spouse_retirement_age != null
        ? solvedPlan.solved_spouse_retirement_age
        : prof.spouse_retirement_age ?? effRetAge1
    );
    const p1EffectivelyRetired =
      Boolean(prof.is_retired) || Boolean(isSolveAge && solvedPlan.already_fi);
    const p2EffectivelyRetired =
      !hasPartner ||
      Boolean(prof.spouse_is_retired) ||
      Boolean(isSolveAge && solvedPlan.already_fi);
    const p1RetYr = p1EffectivelyRetired
      ? baseYear
      : baseYear + Math.max(1, effRetAge1 - p1AgeNow);
    const p2RetYr = p2EffectivelyRetired
      ? baseYear
      : baseYear + Math.max(1, effRetAge2 - p2AgeNow);
    const firstRetYr = hasPartner ? Math.min(p1RetYr, p2RetYr) : p1RetYr;
    const yearsToScheduledRet = Math.max(0, coneStartYear - baseYear);
    const hasPreRetirementWorkingYears =
      yearsToScheduledRet > 0 && !(p1EffectivelyRetired && p2EffectivelyRetired);
    return {
      solvedPlan,
      isSolvedPlanActive,
      isSolveAge,
      hasPartner,
      p1AgeNow,
      p2AgeNow,
      effRetAge1,
      effRetAge2,
      p1EffectivelyRetired,
      p2EffectivelyRetired,
      p1RetYr,
      p2RetYr,
      firstRetYr,
      yearsToScheduledRet,
      hasPreRetirementWorkingYears,
    };
  }

  function renderScorecardTableHtml(view) {
    const sum = view.summary || {};
    const cone = view.cone || {};

    const optGrossEnd = Number(sum.optimal_ending_gross_wealth);
    const naiveGrossEnd = Number(sum.naive_ending_gross_wealth);
    const grossDelta = Number(sum.ending_gross_wealth_delta);

    const optDeferredTax = Number(sum.optimal_ending_deferred_tax);
    const naiveDeferredTax = Number(sum.naive_ending_deferred_tax);
    const deferredSavings = Number(sum.deferred_tax_savings);

    const retSpendOpt = Number(sum.retiree_spendable_optimal);
    const retSpendNaive = Number(sum.retiree_spendable_naive);
    const retSpendDelta = Number(sum.retiree_spendable_delta);
    const lifeSpendOpt = Number(sum.lifetime_spend_optimal || 0);
    const lifeSpendNaive = Number(sum.lifetime_spend_naive || 0);
    const lifeSpendDelta = Number(sum.lifetime_spend_delta || 0);
    const retEffTaxPct = Number(sum.retiree_eff_tax_rate_pct || 0);
    const activeGoalKey = String(sum.optimization_goal || "heirs");
    const goalSubtitleLabel =
      P.OPTIMIZATION_GOAL_LABELS[activeGoalKey] || P.OPTIMIZATION_GOAL_LABELS.heirs;

    const heirOpt = Number(sum.terminal_wealth_optimal);
    const heirNaive = Number(sum.terminal_wealth_naive);
    const heirAlpha = Number(sum.optimization_alpha);

    const taxOpt = Number(sum.lifetime_tax_optimal);
    const taxNaive = Number(sum.lifetime_tax_naive);
    const taxSavings = Number(sum.lifetime_tax_savings);

    const healthOpt = Number(sum.lifetime_health_optimal);
    const healthNaive = Number(sum.lifetime_health_naive);
    const healthSavings = Number(sum.lifetime_health_savings);

    const fricOpt = Number(sum.lifetime_friction_optimal);
    const fricNaive = Number(sum.lifetime_friction_naive);
    const fricSavings = Number(sum.lifetime_friction_savings);

    const rmdOpt = Number(sum.lifetime_rmd_optimal);
    const rmdNaive = Number(sum.lifetime_rmd_naive);
    const rmdReduction = Number(sum.lifetime_rmd_reduction);

    const formatAdvCell = (deltaVal, isSavingsMetric) => {
      if (deltaVal === null || deltaVal === undefined || !Number.isFinite(deltaVal)) {
        return `<td class="num-col field-hint">—</td>`;
      }
      if (Math.abs(deltaVal) < 0.5) {
        return `<td class="num-col">$0</td>`;
      }
      const isBetter = deltaVal > 0;
      const cls = isBetter ? "is-better" : "is-worse";
      const prefix = isSavingsMetric
        ? deltaVal > 0
          ? "Saves "
          : "Costs "
        : deltaVal > 0
        ? "+"
        : "-";
      return `<td class="num-col ${cls}">${prefix}${fmtCurrency(Math.abs(deltaVal))}</td>`;
    };

    const sorrList = Array.isArray(view.sorr?.scenarios) ? view.sorr.scenarios : [];
    const baselineSorr = sorrList.find((sc) => sc && sc.id === "none") || null;
    const activeSorr = sorrList.find((sc) => sc && sc.id === S.SORR_SHOCK_ID) || null;
    const isSorrShockActive = Boolean(
      S.SORR_SHOCK_ID !== "none" &&
        activeSorr &&
        activeSorr.id !== "none" &&
        Number.isFinite(Number(activeSorr.survival_rate_pct)) &&
        Number.isFinite(Number(activeSorr.median_terminal_wealth))
    );

    const baseMcSurv =
      baselineSorr && Number.isFinite(Number(baselineSorr.survival_rate_pct))
        ? Number(baselineSorr.survival_rate_pct)
        : Number(sum.monte_carlo_survival_rate_pct || 0);
    const mcSurv = isSorrShockActive
      ? Number(activeSorr.survival_rate_pct)
      : Number(sum.monte_carlo_survival_rate_pct || 0);
    const survCls = mcSurv >= 90 ? "is-better" : mcSurv < 75 ? "is-worse" : "";
    const survBaselineNote = isSorrShockActive
      ? ` <span class="field-hint">(baseline ${fmtPct(baseMcSurv, 1)})</span>`
      : "";
    const hasNaiveSurvival = Boolean(
      view.hasNaiveCone &&
        view.naiveCone &&
        view.naiveCone.survival_rate_pct !== undefined
    );
    const naiveSurvCellHtml = hasNaiveSurvival
      ? `<td class="num-col">${fmtPct(view.naiveCone.survival_rate_pct, 1)}</td>`
      : `<td class="num-col field-hint">${
          sum.solvency_passed ? "Funded (baseline)" : "Shortfall"
        }</td>`;
    const naiveMcTermWealth =
      (view.naiveCone && view.naiveCone.median_terminal_wealth) ??
      (cone.median_terminal_wealth || 0);
    const baselineMedianWealth =
      baselineSorr && Number.isFinite(Number(baselineSorr.median_terminal_wealth))
        ? Number(baselineSorr.median_terminal_wealth)
        : Number(cone.median_terminal_wealth || 0);
    const endingGrossSubHint = isSorrShockActive
      ? `(Shock MC 50th: ${fmtCurrency(
          activeSorr.median_terminal_wealth
        )} (baseline ${fmtCurrency(baselineMedianWealth)}))`
      : `(MC 50th: ${fmtCurrency(cone.median_terminal_wealth || 0)} vs. ${fmtCurrency(
          naiveMcTermWealth
        )})`;
    const sorrHeaderNoteHtml = isSorrShockActive
      ? `<p class="field-hint" data-scorecard-sorr-note="true"><strong>Sequence shock active: ${escapeHtml(
          activeSorr.label
        )}</strong> — Plan Survival % and Ending Gross Wealth MC 50th rows reflect early-bear stress vs. baseline; deterministic tax, spending, and conversion rows remain at baseline returns.</p>`
      : "";
    const scorecardSpendingPopoverHtml = renderScorecardSpendingPopoverHtml(view);

    return `
      <div class="sub-card-section">
        <div class="sub-card-head">
          <div>
            <div class="field-label-row">
              <h3>Modeled Conversion Plan vs. No-Conversion Baseline (${
                view.isNominal ? "Future Nominal $" : "Today's Real $"
              })</h3>
              <button
                type="button"
                class="info-popover-btn"
                id="btn-scorecard-valuation-info"
                popovertarget="scorecard-valuation-popover"
                aria-label="How ending spendable value and after-tax wealth to heirs are calculated"
              >ⓘ</button>
              <div
                id="scorecard-valuation-popover"
                popover="auto"
                class="eb-popover"
                aria-label="How ending spendable value and after-tax wealth to heirs are calculated"
              >
                <strong>How Ending Valuations Are Calculated</strong>
                <p style="margin:0.35rem 0 0;">
                  <strong>Ending Spendable Value (During Your Lifetime):</strong> Equals <code>Taxable + Cash + Roth + HSA + Beneficiary Roth + (Traditional + Beneficiary Traditional) × (1 − your retirement effective tax rate)</code>. Personal/Beneficiary Roth and HSA balances are valued at <code>1.0×</code> for your own spending, remaining pre-tax Traditional and Beneficiary Traditional balances subtract deferred retirement income taxes (${fmtPct(
                    retEffTaxPct,
                    1
                  )}), and Taxable carries unrealized capital gains during your lifetime.
                </p>
                <p style="margin:0.35rem 0 0;">
                  <strong>Ending After-Tax Wealth to Heirs:</strong> Subtracts the progressive 10-year SECURE 2.0 federal heir tax schedule starting at your configured heir tax rate (net of IRC §691(c) estate-tax relief where applicable) from remaining <code>Traditional + Beneficiary Traditional</code> balances, values <code>Taxable + Cash</code> at <code>1.0×</code> under the IRC §1014 death cost-basis step-up, and applies 10-year tax-free Roth growth to <code>Roth + HSA + Beneficiary Roth</code>.
                </p>
                <p style="margin:0.35rem 0 0;">
                  <strong>Cumulative Retirement Spending:</strong> Sums annual realized retirement-phase spending across your horizon (Today's Real $ sums equal purchasing-power dollars across years) so you can add it directly to either ending valuation above—matching the <strong>Lifetime Spending + Ending Value</strong> score in the Social Security Claiming Age Sweep.
                </p>
              </div>
            </div>
            <p class="field-hint">Side-by-side simulation across identical spending targets, big purchases, and market return paths · Modeled objective: <strong>${escapeHtml(
              goalSubtitleLabel
            )}</strong>. Hypothetical projection from your inputs—verify tax elections, IRMAA lookbacks, ACA credits, and Rule 72(t) schedules with a qualified CPA.</p>
            ${sorrHeaderNoteHtml}
          </div>
        </div>
        <div tabindex="0" role="region" aria-label="Modeled conversion plan comparative scorecard" class="table-wrapper">
          <table class="data-table scorecard-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th class="num-col">Modeled Conversion Plan</th>
                <th class="num-col">No-Conversion Baseline</th>
                <th class="num-col">Advantage (Δ)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Plan Survival %</th>
                <td class="num-col ${survCls}"><strong>${fmtPct(mcSurv, 1)}</strong>${survBaselineNote}</td>
                ${naiveSurvCellHtml}
                <td class="num-col field-hint">—</td>
              </tr>
              <tr>
                <th scope="row">Annual Retirement Spending <span class="field-hint">(Min / Med / Max)</span> <button type="button" class="info-popover-btn" id="btn-scorecard-spending-info" popovertarget="scorecard-spending-popover" aria-label="How annual retirement spending is calculated">ⓘ</button></th>
                <td class="num-col">${fmtCurrency(sum.opt_annual_spend_min)} / <strong>${fmtCurrency(
      sum.opt_annual_spend_median
    )}</strong> / ${fmtCurrency(sum.opt_annual_spend_max)}</td>
                <td class="num-col">${fmtCurrency(sum.naive_annual_spend_min)} / ${fmtCurrency(
      sum.naive_annual_spend_median
    )} / ${fmtCurrency(sum.naive_annual_spend_max)}</td>
                ${formatAdvCell(Number(sum.annual_spend_median_delta), false)}
              </tr>
              <tr>
                <th scope="row">Cumulative Retirement Spending</th>
                <td class="num-col"><strong>${fmtCurrency(lifeSpendOpt)}</strong></td>
                <td class="num-col">${fmtCurrency(lifeSpendNaive)}</td>
                ${formatAdvCell(lifeSpendDelta, false)}
              </tr>
              <tr>
                <th scope="row">Annual Income From Investments <span class="field-hint">(Min / Med / Max)</span></th>
                <td class="num-col">${fmtCurrency(
                  sum.opt_portfolio_income_min
                )} / <strong>${fmtCurrency(
      sum.opt_portfolio_income_median
    )}</strong> / ${fmtCurrency(sum.opt_portfolio_income_max)}</td>
                <td class="num-col">${fmtCurrency(
                  sum.naive_portfolio_income_min
                )} / ${fmtCurrency(
      sum.naive_portfolio_income_median
    )} / ${fmtCurrency(sum.naive_portfolio_income_max)}</td>
                ${formatAdvCell(Number(sum.portfolio_income_median_delta), false)}
              </tr>
              <tr>
                <th scope="row">Ending Gross Wealth <span class="field-hint">${endingGrossSubHint}</span></th>
                <td class="num-col"><strong>${fmtCurrency(optGrossEnd)}</strong></td>
                <td class="num-col">${fmtCurrency(naiveGrossEnd)}</td>
                ${formatAdvCell(grossDelta, false)}
              </tr>
              <tr>
                <th scope="row">Deferred Tax Liability on Traditional</th>
                <td class="num-col">${fmtCurrency(optDeferredTax)}</td>
                <td class="num-col">${fmtCurrency(naiveDeferredTax)}</td>
                ${formatAdvCell(deferredSavings, true)}
              </tr>
              <tr>
                <th scope="row">Ending Spendable Value (During Your Lifetime) <span class="field-hint">(at ${fmtPct(
                  retEffTaxPct,
                  1
                )} retiree tax, 1.0× Roth)</span></th>
                <td class="num-col"><strong>${fmtCurrency(retSpendOpt)}</strong></td>
                <td class="num-col">${fmtCurrency(retSpendNaive)}</td>
                ${formatAdvCell(retSpendDelta, false)}
              </tr>
              <tr>
                <th scope="row">Ending After-Tax Wealth to Heirs</th>
                <td class="num-col"><strong>${fmtCurrency(heirOpt)}</strong></td>
                <td class="num-col">${fmtCurrency(heirNaive)}</td>
                ${formatAdvCell(heirAlpha, false)}
              </tr>
              <tr>
                <th scope="row">Lifetime Taxes Paid</th>
                <td class="num-col">${fmtCurrency(taxOpt)}</td>
                <td class="num-col">${fmtCurrency(taxNaive)}</td>
                ${formatAdvCell(taxSavings, true)}
              </tr>
              <tr>
                <th scope="row">Lifetime Healthcare Net of ACA/IRMAA</th>
                <td class="num-col">${fmtCurrency(healthOpt)}</td>
                <td class="num-col">${fmtCurrency(healthNaive)}</td>
                ${formatAdvCell(healthSavings, true)}
              </tr>
              <tr>
                <th scope="row">Lifetime Taxes + Healthcare Cost</th>
                <td class="num-col">${fmtCurrency(fricOpt)}</td>
                <td class="num-col">${fmtCurrency(fricNaive)}</td>
                ${formatAdvCell(fricSavings, true)}
              </tr>
              <tr>
                <th scope="row">Forced Lifetime RMD Burden</th>
                <td class="num-col">${fmtCurrency(rmdOpt)}</td>
                <td class="num-col">${fmtCurrency(rmdNaive)}</td>
                ${formatAdvCell(rmdReduction, true)}
              </tr>
            </tbody>
          </table>
        </div>
        ${scorecardSpendingPopoverHtml}
      </div>
    `;
  }

  function formatBeneficiaryRuleLabel(rule, recalcSpouse) {
    const r = String(rule || "").toLowerCase();
    if (r === "ten_year_annual_rmd") return "10-Yr + Annual RMD";
    if (r === "ten_year_no_annual") return "10-Yr (No Annual Min)";
    if (r === "lifetime_stretch") {
      return recalcSpouse ? "Spouse Stretch" : "Lifetime Stretch";
    }
    return "Inherited";
  }

  function renderBeneficiaryScheduleAccordionHtml(view, ctx) {
    const scheds = Array.isArray(view.beneficiarySchedules) ? view.beneficiarySchedules : [];
    if (scheds.length === 0) return "";

    const owners = getOwnerLabels();
    const hasPartner = Boolean(ctx.has_partner);
    const traj = view.trajectory || [];
    const trajByYear = new Map(traj.map((t) => [Number(t.year), t]));
    const modeLabel = view.isNominal ? "Future Nominal $" : "Today's Real $";
    const colUnit = view.isNominal ? "Nominal $" : "Today's $";

    const validIds = new Set(scheds.map((s) => String(s.account_id)));
    if (
      S.SELECTED_BENEFICIARY_ACCOUNT_ID !== "all" &&
      !validIds.has(String(S.SELECTED_BENEFICIARY_ACCOUNT_ID))
    ) {
      S.SELECTED_BENEFICIARY_ACCOUNT_ID = "all";
    }

    const ownerNameFor = (ownKey) => {
      if (ownKey === "person_2") return owners.p2;
      if (ownKey === "joint") return "Joint";
      return owners.p1;
    };

    const summaryRowsHtml = scheds
      .map((s) => {
        const rows = Array.isArray(s.rows) ? s.rows : [];
        const firstRow = rows[0] || {};
        const taxLabel = String(s.tax_type || "").toLowerCase() === "roth" ? "Inherited Roth" : "Inherited Traditional";
        const fyLabel = s.final_year ? String(s.final_year) : "Lifetime";
        const fullMandYr0 = Number(s.current_year_mandatory_rmd ?? firstRow.mandatory_rmd ?? 0);
        const remMandYr0 = Number(firstRow.mandatory_rmd ?? fullMandYr0);
        const ytdWithdrawn = Number(s.ytd_rmd_withdrawn || 0);
        const mandSubNote =
          fullMandYr0 > 0.5 && ytdWithdrawn > 0.5 && remMandYr0 <= 0.5
            ? ` <span class="field-hint">(satisfied YTD)</span>`
            : "";
        return `
          <tr>
            <th scope="row">${escapeHtml(s.name || `Account #${s.account_id}`)}</th>
            <td>${escapeHtml(ownerNameFor(s.owner))}</td>
            <td>${escapeHtml(taxLabel)}</td>
            <td>${escapeHtml(formatBeneficiaryRuleLabel(s.rule, s.recalc_spouse))} <button type="button" class="btn btn-sm" data-edit-account="${escapeHtml(
              String(s.account_id)
            )}" aria-label="Edit ${escapeHtml(
              s.name || `Account #${s.account_id}`
            )} withdrawal rule">Edit</button></td>
            <td class="num-col">${escapeHtml(fyLabel)}</td>
            <td class="num-col">${fmtCurrency(s.current_balance ?? firstRow.start_bal ?? 0)}</td>
            <td class="num-col">${fmtCurrency(fullMandYr0)}${mandSubNote}</td>
            <td class="num-col"><strong>${fmtCurrency(s.current_year_optimal_draw ?? firstRow.optimal_draw ?? 0)}</strong></td>
          </tr>
        `;
      })
      .join("");

    const tradNoAnnualScheds = scheds.filter(
      (s) =>
        String(s.tax_type || "").toLowerCase() === "traditional" &&
        String(s.rule || "").toLowerCase() === "ten_year_no_annual"
    );
    const hasMismatchWithYtdRmd = tradNoAnnualScheds.some(
      (s) => Number(s.ytd_rmd_withdrawn || 0) > 0.005
    );
    const noAnnualCalloutHtml = tradNoAnnualScheds
      .map((s) => {
        const acctName = s.name || `Account #${s.account_id}`;
        const ytdAmt = Number(s.ytd_rmd_withdrawn || 0);
        const msg =
          ytdAmt > 0.005
            ? `"${acctName}" is set to 10-Year Rule (no annual RMD) ($0 modeled annual minimum in years 1–9), while your register records ${fmtCurrency(
                ytdAmt
              )} in RMD withdrawals this year. If the original owner had already reached RMD age, update the withdrawal rule to include annual IRS Table I minimums.`
            : `"${acctName}" uses the 10-Year Rule (no annual RMD), which models $0 required minimum withdrawals in years 1–9. Edit the withdrawal rule if the original owner had already reached RMD age.`;
        return `
          <div class="accounting-prompt-banner" role="status" data-accounting-prompt="beneficiary-no-annual-rmd" style="margin-bottom:0.75rem;">
            <span>${escapeHtml(msg)}</span>
            <div class="button-row">
              <button type="button" class="btn btn-primary btn-sm" data-edit-account="${escapeHtml(
                String(s.account_id)
              )}">Edit withdrawal rule…</button>
            </div>
          </div>`;
      })
      .join("");

    const selectOptsHtml = [
      `<option value="all" ${
        S.SELECTED_BENEFICIARY_ACCOUNT_ID === "all" ? "selected" : ""
      }>All Beneficiary Accounts (${scheds.length})</option>`,
    ]
      .concat(
        scheds.map(
          (s) =>
            `<option value="${escapeHtml(String(s.account_id))}" ${
              String(S.SELECTED_BENEFICIARY_ACCOUNT_ID) === String(s.account_id) ? "selected" : ""
            }>${escapeHtml(s.name || `Account #${s.account_id}`)}</option>`
        )
      )
      .join("");

    let detailRows = [];
    if (S.SELECTED_BENEFICIARY_ACCOUNT_ID === "all") {
      const byYr = new Map();
      scheds.forEach((s) => {
        (s.rows || []).forEach((r) => {
          const yr = Number(r.year);
          if (!byYr.has(yr)) {
            byYr.set(yr, {
              year: yr,
              age: r.age,
              spouse_age: r.spouse_age,
              divisor: null,
              mandatory_rmd: 0,
              optimal_draw: 0,
              end_bal: 0,
              divisorCount: 0,
            });
          }
          const agg = byYr.get(yr);
          agg.mandatory_rmd += Number(r.mandatory_rmd || 0);
          agg.optimal_draw += Number(r.optimal_draw || 0);
          agg.end_bal += Number(r.end_bal || 0);
          if (r.divisor !== null && r.divisor !== undefined) {
            agg.divisorCount += 1;
            agg.divisor = agg.divisorCount === 1 ? Number(r.divisor) : null;
          }
        });
      });
      detailRows = Array.from(byYr.values()).sort((a, b) => a.year - b.year);
    } else {
      const activeSched = scheds.find(
        (s) => String(s.account_id) === String(S.SELECTED_BENEFICIARY_ACCOUNT_ID)
      );
      detailRows = activeSched && Array.isArray(activeSched.rows) ? activeSched.rows : [];
    }

    const detailRowsHtml = detailRows
      .map((r) => {
        const tRow = trajByYear.get(Number(r.year)) || {};
        const agesCell =
          hasPartner &&
          (r.spouse_age !== null && r.spouse_age !== undefined
            ? true
            : tRow.spouse_age !== null && tRow.spouse_age !== undefined)
            ? `${r.age ?? tRow.age ?? "—"} / ${r.spouse_age ?? tRow.spouse_age}`
            : String(r.age ?? tRow.age ?? "—");
        const divStr =
          r.divisor !== null && r.divisor !== undefined && Number.isFinite(Number(r.divisor))
            ? Number(r.divisor).toFixed(1)
            : "—";
        const acaCredit = Number(r.aca_subsidy ?? tRow.aca_subsidy ?? 0);
        const totalTax = Number(r.total_tax ?? tRow.total_tax ?? 0);
        return `
          <tr>
            <th scope="row">${r.year}</th>
            <td>${escapeHtml(agesCell)}</td>
            <td class="num-col">${escapeHtml(divStr)}</td>
            <td class="num-col">${fmtCurrency(r.mandatory_rmd || 0)}</td>
            <td class="num-col"><strong>${fmtCurrency(r.optimal_draw || 0)}</strong></td>
            <td class="num-col ${acaCredit > 0 ? "text-green" : ""}">${fmtCurrency(acaCredit)}</td>
            <td class="num-col">${fmtCurrency(totalTax)}</td>
            <td class="num-col">${fmtCurrency(r.end_bal || 0)}</td>
          </tr>
        `;
      })
      .join("");

    const openAttr = S.BENEFICIARY_ACCORDION_OPEN || hasMismatchWithYtdRmd ? "open" : "";
    const acctCountLabel = `${scheds.length} account${scheds.length === 1 ? "" : "s"}`;

    return `
      <details class="eb-accordion" id="beneficiary-rmd-accordion" ${openAttr}>
        <summary>
          <span>Beneficiary IRA &amp; Modeled Withdrawal Schedule (${escapeHtml(acctCountLabel)} · ${
      view.isNominal ? "Nominal $" : "Real $"
    })</span>
        </summary>
        <div class="eb-accordion-body">
          ${noAnnualCalloutHtml}
          <div class="sub-card-head">
            <div>
              <p class="field-hint">Per-account IRS Table I minimums and multi-year modeled draws (${escapeHtml(
                modeLabel
              )}). Inherited IRAs are penalty-free at any age, cannot be converted to Roth, and follow earliest-deadline priority.</p>
            </div>
            <div class="chart-controls-inline stage-calc-toolbar">
              <label for="beneficiary-schedule-account-select">Schedule view:</label>
              <select id="beneficiary-schedule-account-select" data-action="change-beneficiary-schedule-account">
                ${selectOptsHtml}
              </select>
            </div>
          </div>

          <div tabindex="0" role="region" aria-label="Beneficiary IRA account summary" class="table-wrapper" style="margin-bottom:0.75rem;">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Account</th>
                  <th>Owner</th>
                  <th>Tax Type</th>
                  <th>Rule</th>
                  <th class="num-col">Final Year</th>
                  <th class="num-col">Balance (${colUnit})</th>
                  <th class="num-col">This Year Min RMD</th>
                  <th class="num-col">Modeled Draw</th>
                </tr>
              </thead>
              <tbody>${summaryRowsHtml}</tbody>
            </table>
          </div>

          <div tabindex="0" role="region" aria-label="Beneficiary IRA year-by-year withdrawal schedule" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Year</th>
                  <th>${hasPartner ? "Ages (P1 / P2)" : "Age"}</th>
                  <th class="num-col">Table I Factor</th>
                  <th class="num-col">Min RMD (${colUnit})</th>
                  <th class="num-col">Modeled Draw (${colUnit})</th>
                  <th class="num-col">ACA Credit</th>
                  <th class="num-col">Total Tax</th>
                  <th class="num-col">Ending Balance (${colUnit})</th>
                </tr>
              </thead>
              <tbody>${
                detailRowsHtml ||
                '<tr><td colspan="8">No scheduled Beneficiary IRA withdrawals in the projection window.</td></tr>'
              }</tbody>
            </table>
          </div>
        </div>
      </details>
    `;
  }

  function renderDecumulationSection(dec, state) {
    const view = P.getActiveDecumulationView(dec, state);
    const traj = view.trajectory || [];
    const ctx = dec.two_person_context || {};
    const badge =
      dec.sample_basis_badge ||
      state?.widgets?.lifecycle_telemetry?.sample_basis_badge ||
      {};
    const accumBadge =
      dec.accumulation_basis_badge ||
      state?.widgets?.lifecycle_telemetry?.accumulation_basis_badge ||
      badge;
    const lcDet = state?.widgets?.lifecycle_telemetry?.stage_detection || {};
    const activeStage = Number(lcDet.active_stage || 1);
    const isRetiredPlan = Boolean(lcDet.is_retired_plan);
    const showDualAssumptions = !isRetiredPlan || activeStage === 1 || activeStage === 2;
    const hc = badge.applied_return_haircut_label || "0%";
    const infRate = Number(dec.inflation_rate ?? state?.user_profile?.inflation_rate);
    const infPctVal = Math.round(infRate * 10000) / 100;
    const infPctLabel =
      (infPctVal % 1 === 0 ? infPctVal.toFixed(0) : infPctVal.toFixed(2).replace(/0+$/, "")) + "%";

    const modelPortfolios = (WC.defaults ? WC.defaults() : {})?.model_portfolios || [
      { id: "sp500_buy_hold", name: "S&P 500", option_label: "S&P 500 (100% SPY)" },
      { id: "classic_60_40", name: "Classic 60/40", option_label: "Classic 60/40 (60% SPY / 40% AGG)" },
      { id: "boglehead_3_fund", name: "Boglehead 3-Fund", option_label: "Boglehead 3-Fund (60% VTI / 20% VXUS / 20% BND)" },
      { id: "permanent_portfolio", name: "Permanent Portfolio", option_label: "Permanent Portfolio (25% SPY / 25% TLT / 25% IAU / 25% BIL)" },
    ];
    const basisOpts =
      Array.isArray(badge.options) && badge.options.length > 0
        ? badge.options
        : [
            {
              id: "auto",
              label: isRetiredPlan
                ? "Auto (Target Portfolio Strategy — Retired)"
                : "Auto (Classic 60/40 — Pre-Retirement)",
            },
            ...modelPortfolios.map((mp) => ({
              id: mp.id,
              label: mp.option_label || mp.name || mp.id,
            })),
            { id: "target_strategy", label: "Target Portfolio Strategy" },
          ];
    const formatCompactBasisLabel = (opt) =>
      WC.domain.formatCompactReturnBasisOptionLabel(opt, {
        targetStrategyLabel: "Target Strategy",
      });

    const rawSelBasis = String(
      badge.basis_id || state?.user_profile?.retirement_return_basis || "auto"
    );
    const activeBasisId = basisOpts.some((o) => o.id === rawSelBasis)
      ? rawSelBasis
      : String(badge.resolved_basis_id || "classic_60_40");
    const retBasisOptionsHtml = basisOpts
      .map(
        (opt) =>
          `<option value="${escapeHtml(opt.id)}" ${
            activeBasisId === opt.id ? "selected" : ""
          }>${escapeHtml(formatCompactBasisLabel(opt))}</option>`
      )
      .join("");

    const formatCompactSorrLabel = (sc) => {
      const id = String(sc?.id || "");
      const map = {
        none: "Baseline",
        early_bear_2yr: "Early Bear (-20%/-15%)",
        severe_crash_3yr: "Severe (-30%/-15%/-5%)",
        lost_decade_5yr: "5-Yr Stagnation",
      };
      return map[id] || String(sc?.short_label || sc?.label || id);
    };

    const sorrBlock = view.sorr || {};
    const sorrList = Array.isArray(sorrBlock.scenarios) ? sorrBlock.scenarios : [];
    const baselineSorr = sorrList.find((sc) => sc && sc.id === "none") || null;
    const activeSorr = sorrList.find((sc) => sc && sc.id === S.SORR_SHOCK_ID) || null;
    const sorrOptionsHtml = (
      sorrList.length > 0
        ? sorrList
        : [
            { id: "none", short_label: "Baseline", label: "Baseline" },
            { id: "early_bear_2yr", short_label: "Early Bear (-20%/-15%)", label: "Early Bear (-20%/-15%)" },
            { id: "severe_crash_3yr", short_label: "Severe (-30%/-15%/-5%)", label: "Severe (-30%/-15%/-5%)" },
            { id: "lost_decade_5yr", short_label: "5-Yr Stagnation", label: "5-Yr Stagnation" },
          ]
    )
      .map(
        (sc) =>
          `<option value="${escapeHtml(sc.id)}" ${
            S.SORR_SHOCK_ID === sc.id ? "selected" : ""
          }>${escapeHtml(formatCompactSorrLabel(sc))}</option>`
      )
      .join("");

    const scalePillsHtml = [
      { key: "log", label: "Log" },
      { key: "linear", label: "Linear" },
    ]
      .map((sc) => {
        const isAct = S.PROJECTIONS_CHART_SCALE === sc.key;
        return `<button type="button" class="pill-btn ${
          isAct ? "is-active" : ""
        }" data-proj-scale="${sc.key}" aria-pressed="${isAct}">${sc.label}</button>`;
      })
      .join("");

    const pa = dec.plan_assumptions || state?.plan_assumptions || {};
    const fi = pa.fixed_income_sleeves || {};
    const bondTicker = fi.bond_ticker || "BND";
    const cashTicker = fi.cash_ticker || "BIL";
    const bondYieldTicker = fi.bond_yield_ticker || "^TNX";
    const cashYieldTicker = fi.cash_yield_ticker || "^IRX";
    const bondProvenanceText = `${bondTicker} ${Number(fi.bond_real_return_pct).toFixed(1)}% real (${Number(
      fi.bond_volatility_pct
    ).toFixed(1)}% σ)`;
    const cashProvenanceText = `${cashTicker} ${Number(fi.cash_real_return_pct).toFixed(1)}% real (${Number(
      fi.cash_volatility_pct
    ).toFixed(1)}% σ)`;
    const yieldProvenanceText = `${bondYieldTicker} 10-Yr Treasury ${Number(
      fi.bond_nominal_yield_pct
    ).toFixed(2)}% · ${cashYieldTicker} 13-Wk T-Bill ${Number(
      fi.cash_nominal_yield_pct
    ).toFixed(2)}%`;
    const mcRunsCount = Number(pa.mc_runs ?? state?.user_profile?.mc_runs);
    const convModeText =
      pa.do_conversions === false || state?.user_profile?.do_conversions === false
        ? "Disabled (no-conversion baseline)"
        : "Multi-year modeled";
    const activeGoalId = String(
      S.PROJ_OVERRIDES.optimization_goal ||
        pa.optimization_goal ||
        view.summary?.optimization_goal ||
        state?.user_profile?.optimization_goal ||
        "heirs"
    );
    const activeGoalLabel =
      P.OPTIMIZATION_GOAL_LABELS[activeGoalId] || P.OPTIMIZATION_GOAL_LABELS.heirs;

    const returnPopoverHtml = `
      <button
        type="button"
        class="info-popover-btn"
        popovertarget="proj-return-basis-popover"
        aria-label="Assumed return and inflation provenance"
      >ⓘ</button>
      <div id="proj-return-basis-popover" popover="auto" class="eb-popover" aria-label="Assumed return details">
        <strong>Consolidated Plan Assumptions &amp; Data Provenance</strong>
        ${
          showDualAssumptions
            ? `<p style="margin:0.35rem 0 0;"><strong>Working years:</strong> ${P.formatBadgeProvenanceInline(
                accumBadge,
                "Target Portfolio Strategy"
              )} [${escapeHtml(accumBadge.window_label || "full history")}]</p>`
            : ""
        }
        <p style="margin:0.35rem 0 0;"><strong>Retirement years:</strong> ${P.formatBadgeProvenanceInline(
          badge,
          "Classic 60/40"
        )} [${escapeHtml(badge.window_label || "full history")}]</p>
        <p style="margin:0.35rem 0 0;"><strong>Equities:</strong> Modeled on a total-return basis (dividends compound as capital growth rather than forced annual taxable distributions).</p>
        <p style="margin:0.35rem 0 0;"><strong>Taxable bond &amp; cash interest (Form 1040 Line 2b):</strong> Estimated automatically from bond and cash weights using full-sample Treasury yields (${escapeHtml(
          yieldProvenanceText
        )}).</p>
        <p style="margin:0.35rem 0 0;"><strong>Fixed-income sleeves:</strong> ${escapeHtml(
          bondProvenanceText
        )} · ${escapeHtml(cashProvenanceText)}.</p>
        <p style="margin:0.35rem 0 0;"><strong>Inflation assumption:</strong> ${escapeHtml(
          infPctLabel
        )}/yr (configurable in Settings) · ${mcRunsCount} Monte Carlo paths · Roth conversions: ${escapeHtml(
          convModeText
        )} · <strong>Modeling objective:</strong> ${escapeHtml(
          activeGoalLabel
        )} · <strong>Dollar display:</strong> ${
          view.isNominal ? "Future Nominal $" : "Today's Real $"
        }.</p>
        <p style="margin:0.35rem 0 0;">Toolbar selections test scenarios in memory without changing your saved profile unless you click <strong>Save to profile</strong>.</p>
        <p style="margin:0.35rem 0 0;">Historical averages do not guarantee future returns. Use <strong>Return stress</strong> and <strong>Sequence shock</strong> to test lower-return sequences.</p>
        <div class="button-row" style="margin-top:0.5rem;">
          <button type="button" class="btn btn-sm" data-action="jump-to-strategy-backtest">Historical Backtest →</button>
          <button type="button" class="btn btn-sm" data-open-guides-track="taxes_roth_and_healthcare">Browse guides →</button>
        </div>
      </div>
    `;

    const savedProfileState = WC.state.payload;
    const showOverrideBar = P.hasAnyToolbarOverride(savedProfileState);
    const showSaveOverrideBtn = P.hasSaveableOverrides(savedProfileState);
    const overrideBarHtml = showOverrideBar
      ? `<div class="projections-override-bar" id="projections-override-bar" data-callout="projections-override-bar" role="status">
          <span class="projections-override-bar-text">Temporary test — saved profile unchanged</span>
          <div class="projections-override-bar-actions">
            <button type="button" class="btn btn-sm" id="btn-proj-override-reset" data-action="reset-proj-overrides">Reset</button>
            ${
              showSaveOverrideBtn
                ? '<button type="button" class="btn btn-primary btn-sm" id="btn-proj-override-save" data-action="save-proj-overrides">Save to profile</button>'
                : ""
            }
          </div>
        </div>`
      : "";

    const retBasisPopoverHtml = `
      <button
        type="button"
        class="info-popover-btn"
        id="btn-proj-retirement-basis-info"
        popovertarget="proj-retirement-portfolio-popover"
        aria-label="How Retirement portfolio selection works"
      >ⓘ</button>
      <div id="proj-retirement-portfolio-popover" popover="auto" class="eb-popover" aria-label="Retirement portfolio selection details">
        <strong>How Retirement Portfolio Selection Works</strong>
        <p style="margin:0.35rem 0 0;">
          <strong>Auto (default):</strong> Uses <strong>Classic 60/40</strong> while you are working (so an aggressive stock growth portfolio does not skew retirement survival projections), then switches automatically to <strong>Primary Portfolio's saved target strategy</strong> (configured on the <strong>Portfolios</strong> tab) once you are retired.
        </p>
        <p style="margin:0.35rem 0 0;">
          <strong>Target Strategy:</strong> Uses <strong>Primary Portfolio's saved target strategy</strong> from the <strong>Portfolios</strong> tab across all retirement years.
        </p>
        <p style="margin:0.35rem 0 0;">
          <strong>Presets &amp; Saved: … strategies:</strong> Tests any built-in preset or saved strategy from the <strong>Portfolios</strong> tab in memory; click <strong>Save to profile</strong> to save it as your default.
        </p>
      </div>
    `;

    const optGoalPopoverHtml = `
      <button
        type="button"
        class="info-popover-btn"
        id="btn-proj-optimization-goal-info"
        popovertarget="proj-optimization-goal-popover"
        aria-label="How the three tax modeling objectives differ"
      >ⓘ</button>
      <div id="proj-optimization-goal-popover" popover="auto" class="eb-popover" aria-label="Tax modeling objective details">
        <strong>How the Three Tax Modeling Objectives Differ</strong>
        <p style="margin:0.35rem 0 0;">
          <strong>1. Your lifetime portfolio (ignore heir taxes):</strong> Solves for projected <strong>Ending Spendable Value (During Your Lifetime)</strong> (<code>Taxable + Cash + Roth + HSA + Beneficiary Roth + (Traditional + Beneficiary Traditional) × (1 − your retirement effective tax rate)</code>, plus yearly spending under Flexible Guardrails), discounting unspent pre-tax balances by your own baseline retirement effective income tax rate with <code>1.0×</code> Roth (no 10-year post-death heir bonus, death basis step-up, or estate tax).
        </p>
        <p style="margin:0.35rem 0 0;">
          <strong>2. After-tax wealth to heirs (default):</strong> Solves for projected total <strong>after-tax dollars</strong> left to heirs across progressive 10-year SECURE 2.0 federal brackets starting at your configured <strong>Heir tax rate</strong>, 10-year tax-free Roth compounding, and IRC §1014 basis step-up preservation on appreciated Taxable accounts. Often models a <strong>mix of pre-tax and Roth</strong>—converting through lower brackets and stopping before paying higher brackets today than heirs would owe later.
        </p>
        <p style="margin:0.35rem 0 0;">
          <strong>3. Tax-free Roth bequest:</strong> Models leaving <strong>zero pre-tax IRA debt</strong> to heirs—simulating pre-tax conversions toward $0 even into tax brackets above your Heir tax rate so heirs inherit 100% tax-free Roth accounts.
        </p>
        <div class="button-row" style="margin-top:0.5rem;">
          <button type="button" class="btn btn-sm" data-open-guide="why-spreadsheets-fail-at-roth-conversions">Guide: Why retirement spreadsheets fail at Roth conversions →</button>
        </div>
      </div>
    `;

    const wiDec = WC.state.whatIfResult?.what_if?.real?.decumulation || null;
    const canRefineDp = Boolean(dec?.dp_can_refine || wiDec?.dp_can_refine);
    const baseHighOrNa = !dec?.dp_can_refine || String(dec.dp_precision || "standard") === "high";
    const wiHighOrNa =
      !wiDec || !wiDec.dp_can_refine || String(wiDec.dp_precision || "standard") === "high";
    const isDpHighActive = Boolean(canRefineDp && baseHighOrNa && wiHighOrNa);

    const toolbarHtml = `
      <div class="projections-toolbar-bar">
        <search class="stage-calc-toolbar" id="projections-controls-toolbar" aria-label="Projection scenario controls">
          <div class="toolbar-field">
            <label for="retirement-basis-select">Retirement portfolio</label>
            ${retBasisPopoverHtml}
            <select id="retirement-basis-select" data-action="change-retirement-basis">${retBasisOptionsHtml}</select>
          </div>
          <div class="toolbar-field">
            <label for="optimization-goal-select">Modeling objective</label>
            ${optGoalPopoverHtml}
            <select id="optimization-goal-select" data-action="change-optimization-goal">
              <option value="heirs" ${activeGoalId === "heirs" ? "selected" : ""}>After-tax to heirs</option>
              <option value="self" ${activeGoalId === "self" ? "selected" : ""}>Your lifetime portfolio</option>
              <option value="roth_bequest" ${activeGoalId === "roth_bequest" ? "selected" : ""}>Tax-free Roth bequest</option>
            </select>
          </div>
          <label class="toolbar-field" for="haircut-select">
            <span>Return stress</span>
            <select id="haircut-select" data-action="change-haircut">
              <option value="0%" ${hc === "0%" ? "selected" : ""}>0% (historical avg)</option>
              <option value="-1%" ${hc === "-1%" ? "selected" : ""}>-1%/yr</option>
              <option value="-2%" ${hc === "-2%" ? "selected" : ""}>-2%/yr</option>
              <option value="-10% rel" ${hc === "-10% rel" ? "selected" : ""}>-10% of CAGR</option>
              <option value="-20% rel" ${hc === "-20% rel" ? "selected" : ""}>-20% of CAGR</option>
              <option value="-30% rel" ${hc === "-30% rel" ? "selected" : ""}>-30% of CAGR</option>
            </select>
          </label>
          <label class="toolbar-field" for="sorr-shock-select">
            <span>Sequence shock</span>
            <select id="sorr-shock-select" data-action="change-sorr-shock">${sorrOptionsHtml}</select>
          </label>
          <div class="pill-group" role="group" aria-label="Projection cone Y-axis scale">${scalePillsHtml}</div>
          <span class="toolbar-field">Assumed Return ${returnPopoverHtml}</span>
        </search>
        <div class="projections-toolbar-actions">
          ${
            canRefineDp
              ? `<span class="projections-dp-precision-group">
                  <button
                    type="button"
                    class="btn btn-sm ${isDpHighActive ? "is-active" : ""}"
                    id="btn-proj-dp-precision"
                    data-action="run-high-precision-dp"
                    ${isDpHighActive ? "disabled" : ""}
                    aria-pressed="${isDpHighActive ? "true" : "false"}"
                  >${isDpHighActive ? "High Precision Active" : "High-Precision Pass"}</button>
                  <button
                    type="button"
                    class="info-popover-btn"
                    id="btn-proj-dp-precision-info"
                    popovertarget="proj-dp-precision-popover"
                    aria-label="How Standard and High Precision tax passes work"
                  >ⓘ</button>
                </span>
                <div
                  id="proj-dp-precision-popover"
                  popover="auto"
                  class="eb-popover"
                  aria-label="Tax solver precision details"
                >
                  <strong>Standard vs. High-Precision Tax Pass</strong>
                  <p style="margin:0.35rem 0 0;">Standard runs fast daily updates across tight per-account balance bounds and $1,000 Roth conversion steps. High Precision evaluates a finer multi-year balance grid and $250 conversion steps, and stays active across routine checking, savings, and card entries until your plan assumptions change.</p>
                </div>`
              : ""
          }
          <button
            type="button"
            class="btn btn-sm ${S.WHAT_IF_DRAWER_OPEN || WC.state.whatIfResult ? "btn-primary" : ""}"
            id="btn-toggle-what-if-drawer"
            aria-expanded="${S.WHAT_IF_DRAWER_OPEN ? "true" : "false"}"
            aria-controls="what-if-drawer"
          >Test What-If Scenario ▾</button>
        </div>
      </div>
      ${overrideBarHtml}
      ${P.renderWhatIfDrawerHtml(state)}
    `;

    const activeSorrDeltas = computeSorrBaselineDeltas(activeSorr, baselineSorr);
    const sorrBaselineDeltaHtml = activeSorrDeltas
      ? ` · <span class="sorr-baseline-delta">vs. Baseline: <strong>${escapeHtml(
          activeSorrDeltas.survivalText
        )}</strong> survival · <strong>${escapeHtml(
          activeSorrDeltas.p10Text
        )}</strong> 10th pct · <strong>${escapeHtml(
          activeSorrDeltas.medianText
        )}</strong> median</span>`
      : "";
    const sorrCalloutHtml =
      activeSorr && activeSorr.id !== "none"
        ? `<div class="sorr-active-banner" data-callout="sorr-shock">
            <strong>Active Sequence Shock (${escapeHtml(activeSorr.label)}):</strong>
            Plan survival <strong>${fmtPct(activeSorr.survival_rate_pct, 1)}</strong> ·
            10th pct end: <strong>${fmtCurrency(activeSorr.p10_terminal_wealth)}</strong> ·
            Median end: <strong>${fmtCurrency(activeSorr.median_terminal_wealth)}</strong>${sorrBaselineDeltaHtml}
          </div>`
        : "";

    const prof = state?.user_profile || {};
    const owners = getOwnerLabels();
    const hasPartnerScope = Boolean(ctx.has_partner);
    const currentYr =
      traj.length > 0 ? Number(traj[0].year) : Number(WC.fmt.todayIsoLocal().slice(0, 4));
    const coneYearsArr = view.cone?.years || dec?.retirement_wealth_cone?.years || [];
    const coneStartYr =
      coneYearsArr.length > 0
        ? Number(coneYearsArr[0])
        : currentYr +
          Math.max(
            0,
            Number(prof.retirement_age ?? 65) - Number(ctx.person_1_age ?? prof.age ?? 48)
          );
    const coneEndYr =
      coneYearsArr.length > 0
        ? Number(coneYearsArr[coneYearsArr.length - 1])
        : traj.length > 0
        ? Number(traj[traj.length - 1].year) + 1
        : coneStartYr;
    const {
      solvedPlan,
      isSolvedPlanActive,
      p1EffectivelyRetired,
      p2EffectivelyRetired,
      p1RetYr,
      p2RetYr,
      firstRetYr,
      yearsToScheduledRet,
      hasPreRetirementWorkingYears,
    } = resolveProjectionRetirementTimeline({
      dec,
      state,
      baseYear: currentYr,
      coneStartYear: coneStartYr,
    });

    let scopeSubtitleHtml = "";
    const planEndDesc = hasPartnerScope
      ? `ages ${Number(prof.plan_end_age ?? 95)} / ${Number(
          prof.spouse_plan_end_age ?? prof.plan_end_age ?? 95
        )}`
      : `age ${Number(prof.plan_end_age ?? 95)}`;
    if (
      isSolvedPlanActive &&
      (isRetiredPlan || solvedPlan.effectively_retired) &&
      solvedPlan.mode === "solve_spend"
    ) {
      scopeSubtitleHtml = `<p class="field-hint" id="decum-scope-subtitle" style="margin:0 0 0.55rem;">Retired plan on solved ${fmtCurrency(
        solvedPlan.solved_annual_spending
      )}/yr spending (${fmtPct(solvedPlan.swr_target_pct, 1)} of ${fmtCurrency(
        solvedPlan.projected_retirement_wealth_p50
      )} current liquid net worth) — models withdrawals, healthcare, Social Security, and RMDs through ${planEndDesc}.</p>`;
    } else if (isSolvedPlanActive && !isRetiredPlan) {
      if (solvedPlan.mode === "solve_age") {
        const solvedAgeStr =
          hasPartnerScope &&
          solvedPlan.solved_spouse_retirement_age !== null &&
          solvedPlan.solved_spouse_retirement_age !== undefined
            ? `${solvedPlan.solved_retirement_age} / ${solvedPlan.solved_spouse_retirement_age}`
            : `${solvedPlan.solved_retirement_age}`;
        scopeSubtitleHtml = `<p class="field-hint" id="decum-scope-subtitle" style="margin:0 0 0.55rem;">Retiring at solved FI age ${escapeHtml(
          solvedAgeStr
        )} (${
          solvedPlan.solved_retirement_year
        }) — models working paychecks through ${
          solvedPlan.solved_retirement_year
        }, then full retirement withdrawals, healthcare, Social Security, and RMDs through ${planEndDesc}.</p>`;
      } else if (solvedPlan.mode === "solve_spend") {
        const solvedAgeStr =
          hasPartnerScope &&
          solvedPlan.spouse_retirement_age !== null &&
          solvedPlan.spouse_retirement_age !== undefined
            ? `${solvedPlan.retirement_age} / ${solvedPlan.spouse_retirement_age}`
            : `${solvedPlan.retirement_age}`;
        const medSpSub = view.isNominal
          ? Number(
              solvedPlan.nominal_solved_annual_spending ?? solvedPlan.solved_annual_spending ?? 0
            )
          : Number(solvedPlan.solved_annual_spending ?? 0);
        scopeSubtitleHtml = `<p class="field-hint" id="decum-scope-subtitle" style="margin:0 0 0.55rem;">Retiring at age ${escapeHtml(
          solvedAgeStr
        )} (${solvedPlan.retirement_year}) on solved ${fmtCurrency(
          medSpSub
        )}/yr median spending — models working paychecks through ${
          solvedPlan.retirement_year
        }, then full retirement withdrawals, healthcare, Social Security, and RMDs through ${planEndDesc}.</p>`;
      }
    } else if (hasPreRetirementWorkingYears) {
      let retScheduleDesc = "";
      if (hasPartnerScope && firstRetYr > currentYr && firstRetYr < coneStartYr) {
        const earlierName = p1RetYr < p2RetYr ? owners.p1 : owners.p2;
        const earlierAge =
          p1RetYr < p2RetYr
            ? Number(prof.retirement_age ?? 65)
            : Number(prof.spouse_retirement_age ?? prof.retirement_age ?? 65);
        retScheduleDesc = `${escapeHtml(earlierName)} at age ${earlierAge} (${firstRetYr}) and full retirement in ${coneStartYr}`;
      } else if (hasPartnerScope && !p1EffectivelyRetired && !p2EffectivelyRetired) {
        retScheduleDesc = `ages ${Number(prof.retirement_age ?? 65)} / ${Number(
          prof.spouse_retirement_age ?? prof.retirement_age ?? 65
        )} (${coneStartYr})`;
      } else if (hasPartnerScope) {
        const workingName = !p1EffectivelyRetired ? owners.p1 : owners.p2;
        const workingRetAge = !p1EffectivelyRetired
          ? Number(prof.retirement_age ?? 65)
          : Number(prof.spouse_retirement_age ?? prof.retirement_age ?? 65);
        retScheduleDesc = `${escapeHtml(workingName)} at age ${workingRetAge} (${coneStartYr})`;
      } else {
        retScheduleDesc = `age ${Number(prof.retirement_age ?? 65)} (${coneStartYr})`;
      }
      scopeSubtitleHtml = `<p class="field-hint" id="decum-scope-subtitle" style="margin:0 0 0.55rem;">Models working paychecks through scheduled retirement (${retScheduleDesc}), then full retirement withdrawals, healthcare, Social Security, and RMDs through ${planEndDesc}.</p>`;
    }

    let fiAgeGapCalloutHtml = "";
    const tfi = state?.widgets?.lifecycle_telemetry?.accumulation_calculators?.time_to_fi || null;
    if (
      !isSolvedPlanActive &&
      !isRetiredPlan &&
      hasPreRetirementWorkingYears &&
      tfi &&
      Number(tfi.target_fi_number || 0) > 0
    ) {
      const cfWidget = state?.widgets?.cash_flow_run_rate || {};
      const cfRunRate = Number(
        tfi.annual_spending ?? cfWidget.true_normalized_annual_run_rate ?? 0
      );
      const medFiYrs = tfi.already_fi
        ? 0
        : tfi.median_years_to_fi !== null && tfi.median_years_to_fi !== undefined
        ? Number(tfi.median_years_to_fi)
        : null;
      const p90FiYrs = tfi.already_fi
        ? 0
        : tfi.p90_years_to_fi !== null && tfi.p90_years_to_fi !== undefined
        ? Number(tfi.p90_years_to_fi)
        : null;
      if (medFiYrs !== null && yearsToScheduledRet - medFiYrs >= 2.0) {
        const p90Part =
          p90FiYrs !== null ? `, or ${P.formatYearsReadout(p90FiYrs)} yrs at 90th pct` : "";
        const fiGapSpendingPopoverHtml = P.renderFiSpendingBreakdownPopoverHtml({
          buttonId: "btn-fi-gap-spending-info",
          popoverId: "fi-gap-spending-popover",
          state,
          annualSpendingOverride: cfRunRate,
        });
        fiAgeGapCalloutHtml = `
          <div class="accounting-prompt-banner" id="fi-retirement-age-gap-callout" data-callout="fi-earlier-than-retirement" role="status">
            <div>
              <strong>Portfolio reaches Target FI before scheduled retirement:</strong>
              Based on current spending (${fmtCurrency(cfRunRate)}/yr) ${fiGapSpendingPopoverHtml} and Target FI (${fmtCurrency(
          tfi.target_fi_number
        )}), your portfolio reaches FI in a median <strong>${P.formatYearsReadout(
          medFiYrs
        )} yrs (${currentYr + Math.round(medFiYrs)})</strong>${escapeHtml(
          p90Part
        )} — <strong>${P.formatYearsReadout(
          yearsToScheduledRet - medFiYrs
        )} yrs earlier</strong> than full scheduled retirement in <strong>${coneStartYr}</strong>. <strong>Projections &amp; Tax Plan</strong> below continues modeling working paychecks until your Settings retirement ages.
            </div>
            <div class="button-row">
              <button type="button" class="btn btn-sm" data-action="whatif-test-retirement-age">Test earlier retirement in What-If</button>
              <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Edit retirement ages in Settings</button>
            </div>
          </div>
        `;
      } else if (
        (medFiYrs === null && yearsToScheduledRet < 43) ||
        (medFiYrs !== null && medFiYrs - yearsToScheduledRet >= 2.0)
      ) {
        const fiHorizonTxt =
          medFiYrs === null ? "45+ yrs" : `${P.formatYearsReadout(medFiYrs)} yrs`;
        fiAgeGapCalloutHtml = `
          <div class="accounting-prompt-banner" id="fi-retirement-age-gap-callout" data-callout="retirement-earlier-than-fi" role="status">
            <div>
              <strong>Scheduled retirement precedes portfolio-only Target FI:</strong>
              Scheduled retirement in <strong>${coneStartYr}</strong> (in ${yearsToScheduledRet} yrs) arrives before reaching the portfolio-only Target FI nest egg (${fmtCurrency(
          tfi.target_fi_number
        )}, ${escapeHtml(
          fiHorizonTxt
        )}), so post-retirement plan survival in <strong>Projections &amp; Tax Plan</strong> below relies on future Social Security, pensions, or withdrawal adjustments.
            </div>
            <div class="button-row">
              <button type="button" class="btn btn-sm" data-action="whatif-test-retirement-age">Test retirement age in What-If</button>
              <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Edit retirement ages in Settings</button>
            </div>
          </div>
        `;
      }
    }

    const mosaicModeLabel = view.isNominal ? "Future Nominal $" : "Today's Real $";
    const decumConeHeading =
      coneStartYr > currentYr && coneEndYr >= coneStartYr
        ? `Portfolio Projection Cone & Tax Scenario — Retirement ${coneStartYr}–${coneEndYr} (${mosaicModeLabel})`
        : `Portfolio Projection Cone & Tax Scenario (${mosaicModeLabel})`;
    const coneTaxModePillsHtml = [
      { key: "optimal", label: "Modeled Conversions" },
      { key: "naive", label: "No-Conversion" },
    ]
      .map((mode) => {
        const isAct = S.CONE_TAX_MODE === mode.key;
        return `<button type="button" class="pill-btn ${
          isAct ? "is-active" : ""
        }" data-cone-tax-mode="${mode.key}" aria-pressed="${isAct}">${mode.label}</button>`;
      })
      .join("");
    const spendingModePillsHtml = [
      { key: "total", label: "Total Spending" },
      { key: "investments", label: "From Investments" },
    ]
      .map((mode) => {
        const isAct = S.SPENDING_CHART_MODE === mode.key;
        return `<button type="button" class="pill-btn ${
          isAct ? "is-active" : ""
        }" data-spending-mode="${mode.key}" aria-pressed="${isAct}">${mode.label}</button>`;
      })
      .join("");
    const spendingPanelTitle =
      S.SPENDING_CHART_MODE === "investments"
        ? `Annual Income From Investments (${mosaicModeLabel})`
        : `Annual Retirement Spending (${mosaicModeLabel})`;
    const mosaicHtml = `
      <div class="projections-mosaic" id="projections-mosaic">
        <div class="projections-mosaic-primary projections-mosaic-panel">
          <div class="mosaic-panel-header-row">
            <h4 class="mosaic-panel-title" id="decum-cone-title">${escapeHtml(
              decumConeHeading
            )}</h4>
            <div class="pill-group" role="group" aria-label="Projection cone tax scenario view">${coneTaxModePillsHtml}</div>
          </div>
          <div id="decum-cone-chart" class="plotly-chart-host is-flagship-cone" role="img" aria-label="Portfolio Projection Cone and Tax Scenario"></div>
        </div>
        <div class="projections-mosaic-primary projections-mosaic-panel">
          <div class="mosaic-panel-header-row">
            <h4 class="mosaic-panel-title" id="decum-spending-title">${escapeHtml(
              spendingPanelTitle
            )}</h4>
            <div class="pill-group" role="group" aria-label="Annual spending view">${spendingModePillsHtml}</div>
          </div>
          <div id="decum-spending-chart" class="plotly-chart-host" role="img" aria-label="Annual Retirement Spending and Portfolio Income Distribution"></div>
        </div>
        <div class="projections-mosaic-panel">
          <h4 class="mosaic-panel-title" id="decum-buckets-title">Account Balances Over Time</h4>
          <div id="decum-buckets-chart" class="plotly-chart-host" role="img" aria-label="Account Balances Over Time"></div>
        </div>
        <div class="projections-mosaic-panel">
          <div class="field-label-row">
            <h4 class="mosaic-panel-title" id="decum-cashflows-title">Annual Roth Conversions, RMDs &amp; Tax/Healthcare Cost</h4>
            <button
              type="button"
              class="info-popover-btn"
              id="btn-decum-cashflows-info"
              popovertarget="decum-cashflows-popover"
              aria-label="How current-year conversions, RMDs, and taxes are shown"
            >ⓘ</button>
            <div
              id="decum-cashflows-popover"
              popover="auto"
              class="eb-popover"
              aria-label="Full-year vs remaining current-year distributions"
            >
              <strong>Full-Year Totals vs. Remaining This Year</strong>
              <p style="margin:0.35rem 0 0;">Current-year bars display full calendar-year totals (<strong>already recorded YTD in your register + remaining modeled for this year</strong>) so every bar aligns apples-to-apples with <strong>Total Taxes Paid</strong> and future calendar years.</p>
              <p style="margin:0.35rem 0 0;">Hovering over any current-year bar breaks out the exact dollars already taken YTD versus remaining, and the <strong>Current-Year Tax &amp; Distribution Progress</strong> tracker at the top of Projections shows your exact remaining dollars to complete this year.</p>
            </div>
          </div>
          <div id="decum-cashflows-chart" class="plotly-chart-host" role="img" aria-label="Annual Roth Conversions, RMDs, Taxes and Healthcare Cost"></div>
        </div>
      </div>
      <p class="field-hint">Educational mathematical simulation conditioned solely on your assumptions — not financial, investment, legal, or tax advice. Consult a qualified CPA, tax attorney, or fiduciary advisor before acting.</p>
    `;

    const hasPartner = Boolean(ctx.has_partner);
    const hasBeneficiaryAccounts =
      (Array.isArray(view.beneficiarySchedules) && view.beneficiarySchedules.length > 0) ||
      traj.some(
        (t) =>
          Number(t.ben_trad_bal || 0) > 0 ||
          Number(t.ben_roth_bal || 0) > 0 ||
          Number(t.ben_total_draw || 0) > 0 ||
          Number(t.ben_roth_draw || 0) > 0
      );
    const scheduleRowsHtml = traj
      .map((t) => {
        const agesCell =
          hasPartner && t.spouse_age !== null && t.spouse_age !== undefined
            ? `${t.age} / ${t.spouse_age}`
            : String(t.age);
        const healthNet = Number(t.health_cost || 0);
        const acaSub = Number(t.aca_subsidy || 0);
        const irmaaCost = Number(t.irmaa_cost || 0);
        const healthNote =
          acaSub > 0
            ? ` (ACA -${fmtCurrency(acaSub)})`
            : irmaaCost > 0
            ? ` (IRMAA +${fmtCurrency(irmaaCost)})`
            : "";
        return `
          <tr>
            <th scope="row">${t.year}</th>
            <td>${escapeHtml(agesCell)}</td>
            <td class="num-col">${fmtCurrency(t.trad_bal)}</td>
            <td class="num-col">${fmtCurrency(t.roth_bal)}</td>
            <td class="num-col">${fmtCurrency(t.taxable_bal)}</td>
            <td class="num-col"><strong>${fmtCurrency(t.total_bal)}</strong></td>
            <td class="num-col">${fmtCurrency(t.target_spend)}</td>
            <td class="num-col text-green">${fmtCurrency(t.actual_conversion)}</td>
            <td class="num-col">${fmtCurrency(t.forced_rmd)}</td>
            ${
              hasBeneficiaryAccounts
                ? `<td class="num-col">${fmtCurrency(
                    Number(t.ben_total_draw || 0) + Number(t.ben_roth_draw || 0)
                  )}</td>`
                : ""
            }
            <td class="num-col">${fmtCurrency(t.total_tax)}</td>
            <td class="num-col">${fmtCurrency(healthNet)}${escapeHtml(healthNote)}</td>
            <td class="num-col">${fmtPct(Number(t.marginal_rate || 0) * 100, 1)}</td>
          </tr>
        `;
      })
      .join("");

    const sorrRowsHtml = sorrList
      .map((sc) => {
        const isSel = sc.id === S.SORR_SHOCK_ID;
        const shockTxt =
          sc.shock_returns_pct && sc.shock_returns_pct.length > 0
            ? sc.shock_returns_pct.map((v) => `${v > 0 ? "+" : ""}${v}%`).join(", ")
            : "None (full Monte Carlo)";
        const survCls =
          sc.survival_rate_pct >= 90
            ? "text-green"
            : sc.survival_rate_pct >= 75
            ? "text-amber"
            : "text-red";
        const rowDeltas = computeSorrBaselineDeltas(sc, baselineSorr);
        const deltaCellHtml = baselineSorr
          ? sc.id === "none"
            ? `<td class="num-col field-hint">—</td>`
            : `<td class="num-col">${
                rowDeltas
                  ? `${escapeHtml(rowDeltas.survivalText)} · ${escapeHtml(rowDeltas.medianText)}`
                  : "—"
              }</td>`
          : "";
        return `
          <tr class="${isSel ? "is-active-row" : ""}">
            <th scope="row">${escapeHtml(sc.short_label || sc.label)}${
          isSel ? ' <span class="badge-amber">Active</span>' : ""
        }</th>
            <td>${escapeHtml(shockTxt)}</td>
            <td class="num-col ${survCls}"><strong>${fmtPct(sc.survival_rate_pct, 1)}</strong></td>
            <td class="num-col">${fmtCurrency(sc.p10_terminal_wealth)}</td>
            <td class="num-col">${fmtCurrency(sc.median_terminal_wealth)}</td>
            <td class="num-col">${fmtCurrency(sc.p90_terminal_wealth)}</td>
            ${deltaCellHtml}
          </tr>
        `;
      })
      .join("");

    const yearScheduleAccordionHtml = `
      <details class="eb-accordion" id="projections-schedule-accordion">
        <summary>
          <span>Year-by-Year Withdrawal, Conversion &amp; Tax Schedule (${traj.length} years · ${
      view.isNominal ? "Nominal $" : "Real $"
    })</span>
        </summary>
        <div class="eb-accordion-body">
          <div class="sub-card-head" style="margin-bottom:0.55rem;">
            <p class="field-hint">Exports the full year-by-year balances, conversions, RMDs, healthcare, and tax columns in CSV format.</p>
            <button type="button" class="btn btn-sm" id="btn-export-projections-csv">Export schedule (.csv)</button>
          </div>
          ${
            sorrRowsHtml
              ? `<div tabindex="0" role="region" aria-label="Early retirement sequence risk scenarios" class="table-wrapper">
                  <table class="data-table">
                    <thead>
                      <tr>
                        <th>Scenario</th>
                        <th>Early Market Returns</th>
                        <th class="num-col">Plan Survival</th>
                        <th class="num-col">10th Pct End</th>
                        <th class="num-col">Median End</th>
                        <th class="num-col">90th Pct End</th>
                        ${baselineSorr ? '<th class="num-col">vs. Baseline</th>' : ""}
                      </tr>
                    </thead>
                    <tbody>${sorrRowsHtml}</tbody>
                  </table>
                </div>`
              : ""
          }
          <div tabindex="0" role="region" aria-label="Year-by-year withdrawals and taxes" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Year</th>
                  <th>${hasPartner ? "Ages (P1 / P2)" : "Age"}</th>
                  <th class="num-col">Traditional</th>
                  <th class="num-col">Roth + HSA</th>
                  <th class="num-col">Taxable</th>
                  <th class="num-col">Total Portfolio</th>
                  <th class="num-col">Target Spending</th>
                  <th class="num-col">Roth Conversion</th>
                  <th class="num-col">Required RMD</th>
                  ${hasBeneficiaryAccounts ? '<th class="num-col">Beneficiary Draw</th>' : ""}
                  <th class="num-col">Total Tax</th>
                  <th class="num-col">Net Healthcare</th>
                  <th class="num-col">Marginal Rate</th>
                </tr>
              </thead>
              <tbody>${
                scheduleRowsHtml ||
                `<tr><td colspan="${
                  hasBeneficiaryAccounts ? 13 : 12
                }">Add accounts and profile details to generate your year-by-year schedule.</td></tr>`
              }</tbody>
            </table>
          </div>
        </div>
      </details>
    `;

    const ssSweepAccordionHtml =
      typeof P.renderSsSweepAccordionHtml === "function"
        ? P.renderSsSweepAccordionHtml(dec, view, state)
        : "";
    const beneficiaryAccordionHtml = renderBeneficiaryScheduleAccordionHtml(view, ctx);

    return renderWidgetCard({
      widgetId: "decumulation_tax_projection",
      title: "Projections & Tax Plan",
      isWide: true,
      headerHtml: renderProjectionsTaxVintageHeaderHtml(state),
      bodyHtml: `
        ${scopeSubtitleHtml}
        ${fiAgeGapCalloutHtml}
        ${toolbarHtml}
        ${sorrCalloutHtml}
        ${mosaicHtml}
        ${renderScorecardTableHtml(view)}
        ${ssSweepAccordionHtml}
        ${beneficiaryAccordionHtml}
        ${yearScheduleAccordionHtml}
        ${renderTaxAssumptionsPanel(state.tax_assumptions || dec.tax_assumptions, pa)}
      `,
    });
  }

  function getEligibleCapexFundingAccounts(state) {
    return WC.ui.filterDialogAccounts("capex-edit-funding-account", { state });
  }

  function pickDefaultFundingAccountId({
    preferredAccountId = "",
    preferCashAccount = false,
  } = {}) {
    const eligible = getEligibleCapexFundingAccounts(WC.state.payload);
    const hasEligible = (cand) =>
      Boolean(cand) && eligible.some((a) => String(a.id) === String(cand));
    if (hasEligible(preferredAccountId)) {
      return String(preferredAccountId);
    }
    if (hasEligible(S.LAST_USED_FUNDING_ACCOUNT_ID)) {
      return String(S.LAST_USED_FUNDING_ACCOUNT_ID);
    }
    if (preferCashAccount && eligible.length > 0) {
      const cashFirst = eligible
        .filter((a) => ["savings", "checking", "cash"].includes(String(a.account_type || "").toLowerCase()))
        .sort((x, y) => Number(y.total_balance || 0) - Number(x.total_balance || 0));
      const chosen = cashFirst[0] || eligible[0];
      return chosen ? String(chosen.id) : "";
    }
    return "";
  }

  function openAddCapexDialog({ preferredAccountId = "", preferCashAccount = false } = {}) {
    const defaultAid = pickDefaultFundingAccountId({ preferredAccountId, preferCashAccount });
    return openAppDialog("capex-edit-dialog", {
      edit_capex_id: "",
      expected_version: "",
      linked_transaction_id: null,
      origin_type: "planned_future",
      funding_source: "standard",
      owner: "person_1",
      funding_account_id: defaultAid,
      target_date: `${Number(todayIsoLocal().slice(0, 4)) + 1}-07-01`,
      created_date: todayIsoLocal(),
    });
  }

  const computeImpliedEndYearFromLegacyMaxCycles =
    WC.domain.computeImpliedEndYearFromLegacyMaxCycles;

  function openEditCapexDialogById(itemId) {
    const items = WC.state.payload?.widgets?.capex_register?.items || [];
    const item = items.find((it) => Number(it.id) === Number(itemId));
    if (!item) return null;
    const fallbackDate = `${item.start_year ?? Number(todayIsoLocal().slice(0, 4)) + 1}-07-01`;
    const resolvedTargetDate = String(item.target_date || fallbackDate).slice(0, 10);
    const purchaseYear = Number(resolvedTargetDate.slice(0, 4)) || Number(item.start_year || 0);
    const hasExplicitEndYear =
      item.end_year !== null &&
      item.end_year !== undefined &&
      String(item.end_year).trim() !== "";
    const resolvedEndYear = hasExplicitEndYear
      ? String(item.end_year)
      : item.max_cycles !== null &&
        item.max_cycles !== undefined &&
        Number(item.recurrence_years || 0) >= 1
      ? computeImpliedEndYearFromLegacyMaxCycles(
          item.origin_type || "planned_future",
          purchaseYear,
          item.recurrence_years,
          item.max_cycles
        )
      : "";
    return openAppDialog("capex-edit-dialog", {
      edit_capex_id: String(item.id),
      expected_version: String(item.version || 1),
      linked_transaction_id: item.linked_transaction_id ?? null,
      name: item.name || "",
      origin_type: item.origin_type || "planned_future",
      funding_source: item.funding_source || "standard",
      owner: item.owner || "person_1",
      funding_account_id:
        item.funding_account_id !== null && item.funding_account_id !== undefined
          ? String(item.funding_account_id)
          : "",
      cost: String(item.cost ?? 0),
      target_date: resolvedTargetDate,
      created_date: String(item.created_date || todayIsoLocal()).slice(0, 10),
      recurrence_years: String(item.recurrence_years ?? 0),
      ongoing_annual_spend_delta: String(item.ongoing_annual_spend_delta ?? 0),
      end_year: resolvedEndYear,
      notes: item.notes || "",
      is_retired: Boolean(item.is_retired),
    });
  }

  async function refreshAfterCapexMutation({ resetDirtyForms = true } = {}) {
    if (WC.state.activeTab === "accounts") {
      if (WC.accounts?.state) WC.accounts.state.REGISTER_QUERY_RESULT = null;
      await WC.api.refreshAccountsOrDeferDashboard({
        resetDirtyForms,
        skipRegisterFetch: true,
      });
      if (typeof WC.accounts?.fetchFilteredRegisterTransactions === "function") {
        await WC.accounts.fetchFilteredRegisterTransactions();
      }
    } else {
      await WC.api.refreshDashboard({ resetDirtyForms });
    }
  }

  async function deleteCapexItemWithConfirm({
    itemId,
    itemName = "this item",
    expectedVersion = null,
    closeDialog = false,
    noticeMessage = null,
  } = {}) {
    const cleanId = String(itemId || "").trim();
    if (!cleanId) return false;
    const cleanName = String(itemName || "").trim() || "this item";
    const confirmed = await confirmDestructiveAction({
      title: "Delete big purchase item?",
      message: `Remove "${cleanName}" from your scheduled big purchases and replacements?`,
      confirmLabel: "Delete item",
    });
    if (!confirmed) return false;
    const verNum =
      expectedVersion !== null && expectedVersion !== undefined && expectedVersion !== ""
        ? Number(expectedVersion)
        : NaN;
    const delUrl =
      Number.isFinite(verNum) && verNum > 0
        ? `/api/capex/${encodeURIComponent(cleanId)}?expected_version=${encodeURIComponent(verNum)}`
        : `/api/capex/${encodeURIComponent(cleanId)}`;
    await withGlobalBusy("Deleting big purchase item…", async () => {
      try {
        await WC.api.request(delUrl, { method: "DELETE" });
        S.CAPEX_ACCORDION_OPEN = true;
        if (closeDialog) {
          const dlg = document.getElementById("capex-edit-dialog");
          if (dlg && typeof dlg.close === "function") dlg.close();
        }
        await refreshAfterCapexMutation({ resetDirtyForms: closeDialog });
        showNotice(noticeMessage || `Deleted "${cleanName}".`, false);
      } catch (err) {
        if (closeDialog) {
          const msg = (err && (err.userMessage || err.message)) || String(err);
          const capexFormEl = document.getElementById("capex-edit-form");
          if (capexFormEl) showFormError(capexFormEl, msg);
          if (err && err.status === 409) {
            await refreshAfterCapexMutation({ resetDirtyForms: true });
            const freshItem = (WC.state.payload?.widgets?.capex_register?.items || []).find(
              (it) => String(it.id) === cleanId
            );
            const verInp = document.getElementById("capex-expected-version");
            if (freshItem && verInp) {
              verInp.value = String(freshItem.version ?? 1);
            }
          }
          showNotice(msg, true);
          return;
        }
        if (err && err.status === 409) {
          await refreshAfterCapexMutation({ resetDirtyForms: false });
        }
        throw err;
      }
    });
    return true;
  }

  async function completeCapexItemById(
    itemId,
    { linkedTransactionId = null, expectedVersion = null } = {}
  ) {
    const body = {};
    if (linkedTransactionId !== null && linkedTransactionId !== undefined && Number(linkedTransactionId) > 0) {
      body.linked_transaction_id = Number(linkedTransactionId);
    }
    if (expectedVersion !== null && expectedVersion !== undefined && Number(expectedVersion) > 0) {
      body.expected_version = Number(expectedVersion);
    }
    const busyMsg = body.linked_transaction_id
      ? "Linking big purchase to register entry…"
      : "Marking big purchase completed…";
    await withGlobalBusy(busyMsg, async () => {
      try {
        const updated = await WC.api.request(
          `/api/capex/${encodeURIComponent(itemId)}/complete`,
          {
            method: "POST",
            body: JSON.stringify(body),
          }
        );
        S.CAPEX_ACCORDION_OPEN = true;
        await refreshAfterCapexMutation({ resetDirtyForms: false });
        const label = updated?.name ? `"${updated.name}"` : "big purchase";
        showNotice(
          body.linked_transaction_id
            ? `Linked ${label} to register entry #${body.linked_transaction_id}.`
            : `Marked ${label} completed.`,
          false
        );
      } catch (err) {
        if (err && err.status === 409) {
          await refreshAfterCapexMutation({ resetDirtyForms: false });
        }
        throw err;
      }
    });
  }

  function renderCapexSection(capex, state) {
    const isNomCapex = P.isNominalDollarsMode(state || WC.state.payload);
    const items = capex?.items || [];
    const owners = getOwnerLabels();
    const schedule = (capex?.lumpy_schedule || []).filter(
      (s) =>
        s.capex_outflow > 0 ||
        Number(s.qcd_outflow || 0) > 0 ||
        s.windfall_inflow > 0 ||
        s.ongoing_spend_delta !== 0
    );

    const activeItems = items.filter((it) => !it.is_retired);
    const totalAnnualSetAside = Number(capex?.amortized_capex_annual || 0);
    const totalOngoingDelta = Number(capex?.active_ongoing_spend_delta || 0);
    const totalReserved = Number(capex?.total_reserved_dollars || 0);

    const itemRows = items
      .map((it) => {
        const isQcdItem = String(it.funding_source || "standard") === "qcd";
        const qcdOwnerLbl =
          String(it.owner || "person_1") === "person_2" ? owners.p2 : owners.p1;
        const cadenceParts = [];
        cadenceParts.push(
          Number(it.recurrence_years || 0) > 0 ? `Every ${it.recurrence_years} yrs` : "One-time"
        );
        if (it.end_year) cadenceParts.push(`thru ${it.end_year}`);
        if (it.max_cycles) cadenceParts.push(`max ${it.max_cycles}×`);
        const annualImpactParts = [];
        const daysUntil =
          it.days_until_due !== null && it.days_until_due !== undefined
            ? Number(it.days_until_due)
            : null;
        if (Number(it.annual_amortized_cost || 0) !== 0) {
          annualImpactParts.push(`${fmtCurrency(it.annual_amortized_cost)}/yr set-aside`);
        } else if (!it.is_retired && !isQcdItem && Number(it.daily_saving_pace || 0) > 0) {
          if (daysUntil !== null && daysUntil > 0 && daysUntil < 30) {
            annualImpactParts.push(`${fmtCurrency(it.daily_saving_pace)}/day pace`);
          } else {
            annualImpactParts.push(`${fmtCurrency(it.monthly_saving_pace)}/mo pace`);
          }
        }
        if (Number(it.ongoing_annual_spend_delta || 0) !== 0) {
          annualImpactParts.push(`${fmtSignedCurrency(it.ongoing_annual_spend_delta)}/yr ongoing`);
        }
        if (isQcdItem && annualImpactParts.length === 0) {
          annualImpactParts.push("Tax-free IRA QCD ($0 tax)");
        }
        const accruedAmt = Number(it.accrued_reserve || 0);
        const isDueNow = Boolean(it.is_due_or_overdue) && !it.is_retired;
        const statusHtml = it.is_retired
          ? '<span class="badge-muted">Paused</span>'
          : isDueNow
          ? `<span class="badge-amber">Due · ${fmtCurrency(accruedAmt)} reserved</span>`
          : accruedAmt > 0
          ? `<span class="badge-green">Active</span> <span class="field-hint">${fmtCurrency(
              accruedAmt
            )} reserved</span>`
          : '<span class="badge-green">Active</span>';
        const targetDateCell = String(it.target_date || it.start_year || "");
        const fundingAcctHtml =
          !isQcdItem && it.funding_account_name
            ? `<div class="field-hint">${escapeHtml(it.funding_account_name)}</div>`
            : "";
        return `
          <tr>
            <th scope="row">${escapeHtml(it.name)}${
          isQcdItem
            ? ` <span class="badge-green">QCD · ${escapeHtml(
                qcdOwnerLbl
              )} · Tax-free IRA QCD ($0 tax)</span>`
            : ""
        }</th>
            <td>${escapeHtml(P.ORIGIN_TYPE_LABELS[it.origin_type] || it.origin_type)}${fundingAcctHtml}</td>
            <td class="num-col ${Number(it.cost) < 0 ? "text-red" : "text-green"}">${fmtCurrency(
          it.cost
        )}</td>
            <td class="num-col register-date-cell">${escapeHtml(targetDateCell)}</td>
            <td>${escapeHtml(cadenceParts.join(" · "))}</td>
            <td class="num-col">${escapeHtml(annualImpactParts.join(" + ") || "—")}</td>
            <td>${statusHtml}</td>
            <td class="row-actions">
              ${
                isDueNow
                  ? `<button type="button" class="btn btn-primary btn-sm" data-complete-capex="${
                      it.id
                    }" data-expected-version="${it.version || 1}">Mark completed</button>`
                  : ""
              }
              <button type="button" class="btn btn-sm" data-edit-capex="${it.id}">Edit</button>
              <button type="button" class="btn btn-sm" data-toggle-capex-retired="${
                it.id
              }" data-expected-version="${it.version || 1}" data-currently-retired="${
          it.is_retired ? "true" : "false"
        }">${it.is_retired ? "Resume" : "Pause"}</button>
              <button type="button" class="btn btn-sm" data-delete-capex="${
                it.id
              }" data-expected-version="${it.version || 1}" data-capex-name="${escapeHtml(it.name)}">Delete</button>
            </td>
          </tr>
        `;
      })
      .join("");

    const schedRows = schedule
      .map((s) => {
        const cOut = Number(s.capex_outflow || 0);
        const qOut = Number(s.qcd_outflow || 0);
        const outCell =
          cOut > 0 && qOut > 0
            ? `${fmtCurrency(cOut)} + ${fmtCurrency(qOut)} QCD`
            : qOut > 0
            ? `${fmtCurrency(qOut)} (QCD)`
            : fmtCurrency(cOut);
        return `
        <tr>
          <th scope="row">${s.year} (Age ${s.age})</th>
          <td class="num-col text-red">${outCell}</td>
          <td class="num-col text-green">${fmtCurrency(s.windfall_inflow)}</td>
          <td class="num-col">${fmtCurrency(s.ongoing_spend_delta)}/yr</td>
          <td>${escapeHtml((s.events || []).join("; ") || "Ongoing spending change")}</td>
        </tr>
      `;
      })
      .join("");

    const openAttr = S.CAPEX_ACCORDION_OPEN ? "open" : "";

    return `
      <article class="widget-card is-wide" data-widget-id="capex_register">
        <details class="eb-accordion" id="capex-accordion" ${openAttr}>
          <summary>
            <span>Big Purchases &amp; Replacements</span>
            <span class="capex-summary-meta">
              <span class="badge-muted">${activeItems.length} active (${items.length} total)</span>
              ${
                totalReserved > 0
                  ? `<span class="badge-muted">${fmtCurrency(totalReserved)} reserved</span>`
                  : ""
              }
              <span class="badge-muted">${fmtCurrency(totalAnnualSetAside)}/yr set-aside</span>
              ${
                totalOngoingDelta !== 0
                  ? `<span class="badge-muted">${fmtSignedCurrency(totalOngoingDelta)}/yr ongoing</span>`
                  : ""
              }
            </span>
          </summary>
          <div class="eb-accordion-body">
            <div class="sub-card-head">
              <p class="field-hint">Track cars, roofs, remodels, or downsizing proceeds, assign an eligible funding account to monitor set-aside progress, and flow each outlay into your Overview budget and retirement timeline.</p>
              <button type="button" class="btn btn-primary btn-sm" id="btn-open-add-capex">+ Add big purchase</button>
            </div>
            <div tabindex="0" role="region" aria-label="Big purchases and replacements" class="table-wrapper">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Item</th>
                    <th>Source / Account</th>
                    <th class="num-col">Cost / Proceeds</th>
                    <th class="num-col">Target Date</th>
                    <th>Cadence / End</th>
                    <th class="num-col">Annual Impact</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>${
                  itemRows ||
                  '<tr><td colspan="8">No big purchases added yet. Click "+ Add big purchase" to schedule one.</td></tr>'
                }</tbody>
              </table>
            </div>
            <details class="eb-accordion" id="capex-schedule-accordion">
              <summary>
                <span>Upcoming Multi-Year Purchase Schedule (${schedule.length} scheduled years)${
      isNomCapex ? " (Today's Real $)" : ""
    }</span>
              </summary>
              <div class="eb-accordion-body">
                <div tabindex="0" role="region" aria-label="Upcoming big purchases by year" class="table-wrapper">
                  <table class="data-table">
                    <thead>
                      <tr>
                        <th>Year (Age)</th>
                        <th class="num-col">Purchase outflow</th>
                        <th class="num-col">Sale / windfall</th>
                        <th class="num-col">Ongoing change</th>
                        <th>Scheduled items</th>
                      </tr>
                    </thead>
                    <tbody>${
                      schedRows ||
                      '<tr><td colspan="5">No upcoming big purchases scheduled in this horizon.</td></tr>'
                    }</tbody>
                  </table>
                </div>
              </div>
            </details>
          </div>
        </details>
      </article>
    `;
  }

  function renderUnconfiguredProfileBannerHtml(state) {
    const prof = state?.user_profile || WC.state.payload?.user_profile || {};
    const isConfigured = Boolean(prof.profile_configured);
    return `
      <div id="unconfigured-profile-banner" class="unconfigured-profile-banner" role="status" ${
        isConfigured ? "hidden" : ""
      }>
        <span><strong>Default household profile active:</strong> Review your birth year, filing status, state, and retirement details in Settings for personalized projections.</span>
        <button type="button" class="btn btn-sm btn-primary" id="btn-unconfigured-goto-settings">Review profile in Settings →</button>
      </div>
    `;
  }

  function renderProjectionsTaxVintageHeaderHtml(state) {
    const taxModelYr = Number(
      WC.state.runtimeConfig?.statutory_tax_model_year ||
        state?.tax_assumptions?.tax_year ||
        state?.widgets?.decumulation_tax_projection?.tax_assumptions?.tax_year
    );
    if (!Number.isInteger(taxModelYr) || taxModelYr <= 0) {
      throw new Error("Missing statutory_tax_model_year in runtime config.");
    }
    const trackerYr = Number(state?.widgets?.lifecycle_telemetry?.ytd_tax_action_tracker?.year);
    const asOfYrStr = String(
      state?.widgets?.account_registers?.as_of_date ||
        WC.state.payload?.widgets?.account_registers?.as_of_date ||
        ""
    ).slice(0, 4);
    const asOfYr = /^\d{4}$/.test(asOfYrStr) ? Number(asOfYrStr) : 0;
    const currentUserYr =
      Number.isInteger(trackerYr) && trackerYr > 0
        ? trackerYr
        : Number.isInteger(asOfYr) && asOfYr > 0
          ? asOfYr
          : Number(String(todayIsoLocal()).slice(0, 4));
    const isPastVintage = Number.isInteger(currentUserYr) && currentUserYr > taxModelYr;
    const pillClass = isPastVintage ? "badge-amber" : "freshness-badge";
    const vintageState = isPastVintage ? "amber" : "current";
    const safeTaxYr = escapeHtml(String(taxModelYr));
    const safeCurYr = escapeHtml(String(currentUserYr));
    const ariaLabel = `About ${safeTaxYr} IRS, Social Security, and Medicare tax schedules`;
    const leadSentence = isPastVintage
      ? `Your household calendar year (${safeCurYr}) is later than the ${safeTaxYr} IRS, Social Security Administration, and CMS Medicare base-year schedules built into this version of Ebenezer Money.`
      : `This version models published ${safeTaxYr} IRS, Social Security Administration, and CMS Medicare base-year schedules.`;
    return `
      <span id="projections-tax-vintage-pill" class="${pillClass}" data-tax-vintage-state="${vintageState}">${safeTaxYr} Tax Rules</span>
      <button
        type="button"
        class="info-popover-btn"
        id="btn-projections-tax-vintage-info"
        popovertarget="projections-tax-vintage-popover"
        aria-controls="projections-tax-vintage-popover"
        aria-label="${ariaLabel}"
      >ⓘ</button>
      <div
        id="projections-tax-vintage-popover"
        popover="auto"
        class="eb-popover"
        aria-label="${ariaLabel}"
      >
        <strong>${safeTaxYr} IRS, Social Security &amp; Medicare Tax Schedules</strong>
        <p style="margin:0.35rem 0 0;">${leadSentence} Multi-year projections index income tax brackets, standard deductions, retirement contribution limits, Social Security thresholds, and Medicare IRMAA tiers forward from the ${safeTaxYr} base year at your inflation assumption.</p>
      </div>
    `;
  }

  function renderInitialSyncProjectionsCardHtml(lc, effState) {
    const det = lc?.stage_detection || {};
    const stageName = String(det.name || "Accumulation");
    return renderWidgetCard({
      widgetId: "decumulation_tax_projection",
      title: "Projections & Tax Plan",
      isWide: true,
      headerHtml: `<span class="freshness-badge">${escapeHtml(stageName)}</span>${renderProjectionsTaxVintageHeaderHtml(effState)}`,
      bodyHtml: `
        <div class="actual-returns-empty-state" id="projections-initial-sync-card" role="region" aria-labelledby="projections-initial-sync-heading">
          <h3 id="projections-initial-sync-heading" style="margin:0 0 0.35rem;">Download Closing Market Prices to Run Projections</h3>
          <p class="field-hint" style="margin:0;">
            Ebenezer Money ships without pre-bundled stock or ETF price history. Perform a one-time sync to download daily closing prices for core reference ETFs and yields (<code>SPY</code>, <code>AGG</code>, <code>VTI</code>, <code>VXUS</code>, <code>BND</code>, <code>TLT</code>, <code>IAU</code>, <code>BIL</code>, <code>QQQ</code>, <code>^IRX</code>, <code>^TNX</code>) plus any tickers held in your registers before computing historical return, volatility, and lifetime tax projections.
          </p>
          <div class="button-row" style="margin-top:0.65rem;">
            <button type="button" class="btn btn-primary" data-action="trigger-initial-eod-sync">Download closing prices</button>
          </div>
        </div>
      `,
    });
  }

  function renderGrid(gridEl, state) {
    const effState = P.getEffectiveProjectionsPayload(state);
    const lc = effState?.widgets?.lifecycle_telemetry || {};
    const dec = effState?.widgets?.decumulation_tax_projection || {};
    const capex =
      state?.widgets?.capex_register ||
      WC.state.payload?.widgets?.capex_register ||
      effState?.widgets?.capex_register ||
      {};
    const requiresInitialSync = Boolean(
      effState?.market_price_freshness?.requires_initial_eod_sync ||
        lc?.requires_initial_eod_sync ||
        dec?.requires_initial_eod_sync
    );

    if (requiresInitialSync) {
      gridEl.innerHTML =
        renderUnconfiguredProfileBannerHtml(state) +
        renderInitialSyncProjectionsCardHtml(lc, effState) +
        renderCapexSection(capex, effState);
      return;
    }

    gridEl.innerHTML =
      renderUnconfiguredProfileBannerHtml(state) +
      P.renderLifecycleStageSection(lc, effState) +
      P.renderTaxAndSeppActionsCardHtml(lc, effState) +
      renderDecumulationSection(dec, effState) +
      renderCapexSection(capex, effState);
  }

  function syncCapexFormSaveButtonState() {
    const submitBtn = document.getElementById("btn-submit-capex-dialog");
    if (!submitBtn) return;
    const nameVal = String(document.getElementById("capex-edit-name")?.value || "").trim();
    const costRaw = String(document.getElementById("capex-edit-cost")?.value ?? "").trim();
    const costNum = Number(costRaw);
    const targetDateRaw = String(
      document.getElementById("capex-edit-target-date")?.value ?? ""
    ).trim();
    const createdDateWrap = document.getElementById("capex-edit-created-date-wrap");
    const createdDateRaw = String(
      document.getElementById("capex-edit-created-date")?.value ?? ""
    ).trim();
    const recRaw = String(
      document.getElementById("capex-edit-recurrence")?.value ?? "0"
    ).trim();
    const endYearWrap = document.getElementById("capex-edit-end-year-wrap");
    const endYearInp = document.getElementById("capex-edit-end-year");
    const endYearRaw = String(endYearInp?.value ?? "").trim();
    const purchaseYear = /^\d{4}-\d{2}-\d{2}$/.test(targetDateRaw)
      ? Number(targetDateRaw.slice(0, 4))
      : NaN;
    const [minCapexYr] = WC.bounds.range("capex_year");
    const [minCapexCost, maxCapexCost] = WC.bounds.range("capex_cost");
    const maxCapexNameLen = WC.bounds.maxLen("capex_name_max_len");

    if (endYearInp && Number.isFinite(purchaseYear)) {
      endYearInp.setAttribute("min", String(Math.max(minCapexYr, purchaseYear)));
    }

    const nameOk = nameVal.length > 0 && nameVal.length <= maxCapexNameLen;
    const costOk =
      costRaw !== "" &&
      Number.isFinite(costNum) &&
      costNum >= minCapexCost &&
      costNum <= maxCapexCost &&
      Math.abs(costNum) >= 0.005;
    const targetOk = /^\d{4}-\d{2}-\d{2}$/.test(targetDateRaw);
    const createdVisible = Boolean(createdDateWrap && !createdDateWrap.hidden);
    const createdOk =
      !createdVisible ||
      (/^\d{4}-\d{2}-\d{2}$/.test(createdDateRaw) &&
        (!targetOk || createdDateRaw <= targetDateRaw));
    const endVisible = Boolean(endYearWrap && !endYearWrap.hidden);
    const schedCheck = WC.domain.validateCapexScheduleFields({
      recurrenceRaw: recRaw,
      endYearRaw: endVisible ? endYearRaw : "",
      purchaseYear: Number.isFinite(purchaseYear) ? purchaseYear : 0,
    });
    const schedOk = recRaw !== "" && Boolean(schedCheck.ok);

    submitBtn.disabled = !(nameOk && costOk && targetOk && createdOk && schedOk);
  }

  function syncCapexDialogFundingFields(preferredFundingAccountId) {
    const fundingSel = document.getElementById("capex-edit-funding-source");
    const fundingHintEl = document.getElementById("capex-funding-hint");
    const originSel = document.getElementById("capex-edit-origin");
    const ownerWrap = document.getElementById("capex-edit-owner-wrap");
    const ownerSel = document.getElementById("capex-edit-owner");
    const fundingAcctWrap = document.getElementById("capex-edit-funding-account-wrap");
    const fundingAcctSel = document.getElementById("capex-edit-funding-account");
    const createdDateWrap = document.getElementById("capex-edit-created-date-wrap");
    const targetDateLbl = document.getElementById("capex-edit-target-date-label");
    const recInp = document.getElementById("capex-edit-recurrence");
    const endYearWrap = document.getElementById("capex-edit-end-year-wrap");
    const owners = getOwnerLabels();
    if (ownerSel) {
      const curOwner = String(ownerSel.value || "person_1");
      ownerSel.innerHTML = [
        `<option value="person_1" ${curOwner !== "person_2" ? "selected" : ""}>${escapeHtml(
          owners.p1
        )}</option>`,
        owners.hasPartner
          ? `<option value="person_2" ${curOwner === "person_2" ? "selected" : ""}>${escapeHtml(
              owners.p2
            )}</option>`
          : "",
      ].join("");
      if (!owners.hasPartner) {
        ownerSel.value = "person_1";
      }
    }
    if (fundingAcctSel) {
      const curAcctVal =
        preferredFundingAccountId !== undefined
          ? String(preferredFundingAccountId ?? "")
          : String(fundingAcctSel.value || "");
      WC.ui.applyDialogAccountSelect(fundingAcctSel, "capex-edit-funding-account", {
        selectedAccountId: curAcctVal,
      });
    }
    const isQcd = String(fundingSel?.value || "standard") === "qcd";
    const originVal = String(originSel?.value || "planned_future");
    if (fundingHintEl) {
      fundingHintEl.textContent = isQcd
        ? "Direct tax-free IRA gift to charity (up to $111,000/yr per person; modeled from calendar-year age 70, while IRS rules require your exact age-70½ birthday on the gift date). Counts toward personal RMDs with $0 taxable income."
        : "Draws from your linked funding account or general portfolio in the scheduled year (repeating items are set aside evenly in your normalized budget).";
    }
    if (ownerWrap) {
      ownerWrap.hidden = !isQcd;
    }
    if (fundingAcctWrap) {
      fundingAcctWrap.hidden = isQcd;
    }
    if (createdDateWrap) {
      createdDateWrap.hidden = !(originVal === "planned_future" && !isQcd);
    }
    if (targetDateLbl) {
      targetDateLbl.textContent =
        originVal === "pre_existing_asset"
          ? "Prior purchase date"
          : originVal === "register_linked"
          ? "Purchase date"
          : "Planned purchase date";
    }
    const recNum = Number(recInp?.value || 0);
    if (endYearWrap) {
      endYearWrap.hidden = !(Number.isFinite(recNum) && recNum >= 1);
    }
    syncCapexFormSaveButtonState();
  }

  function bindCapexDialogHandlers() {
    if (S.CAPEX_DIALOG_BOUND) return;
    S.CAPEX_DIALOG_BOUND = true;
    WC.registerDialogHook("capex-edit-dialog", {
      beforeOverrides(_dialog, overrides) {
        syncCapexDialogFundingFields(overrides?.funding_account_id);
      },
      afterOverrides(_dialog, overrides) {
        const isEdit = Boolean(overrides && overrides.edit_capex_id);
        const titleEl = document.getElementById("capex-edit-dialog-title");
        const submitBtn = document.getElementById("btn-submit-capex-dialog");
        const delBtn = document.getElementById("btn-delete-capex-from-dialog");
        const originSel = document.getElementById("capex-edit-origin");
        const linkedHintEl = document.getElementById("capex-linked-tx-hint");
        const rawLinkedId = overrides?.linked_transaction_id;
        const hasLinkedTx =
          rawLinkedId !== null &&
          rawLinkedId !== undefined &&
          String(rawLinkedId).trim() !== "" &&
          Number(rawLinkedId) > 0;

        if (titleEl) {
          titleEl.textContent = isEdit ? "Edit Big Purchase" : "Add Big Purchase";
        }
        if (submitBtn) {
          submitBtn.textContent = isEdit ? "Save changes" : "Add purchase";
        }
        if (delBtn) {
          delBtn.hidden = !isEdit;
        }
        if (originSel) {
          const regOpt = originSel.querySelector('option[value="register_linked"]');
          if (regOpt) {
            regOpt.disabled = !hasLinkedTx;
            regOpt.hidden = !hasLinkedTx;
          }
          if (hasLinkedTx) {
            originSel.value = overrides.origin_type || "register_linked";
          } else if (originSel.value === "register_linked") {
            originSel.value = isEdit ? "pre_existing_asset" : "planned_future";
          }
        }
        syncCapexDialogFundingFields(overrides?.funding_account_id);
        const pausedLabelSpan = document.querySelector('label[for="capex-edit-paused"] span');
        if (pausedLabelSpan) {
          pausedLabelSpan.textContent = hasLinkedTx
            ? "Pause Big Purchase exclusion & future replacements (counts linked register entry as regular 12-month spending)"
            : "Pause item (exclude from active run-rate and projections)";
        }
        if (linkedHintEl) {
          if (hasLinkedTx) {
            const txIdNum = Number(rawLinkedId);
            const recentTxs =
              WC.state.payload?.widgets?.account_registers?.transactions ||
              [];
            const matchTx = recentTxs.find((t) => Number(t.id) === txIdNum);
            linkedHintEl.textContent = matchTx
              ? `Linked register entry #${txIdNum}: ${matchTx.posted_date} · ${matchTx.payee} (${fmtCurrency(
                  matchTx.amount
                )})`
              : `Linked register entry #${txIdNum} (${
                  overrides.target_date || overrides.start_year || ""
                } · ${fmtCurrency(Number(overrides.cost || 0))})`;
            linkedHintEl.hidden = false;
          } else {
            linkedHintEl.textContent = "";
            linkedHintEl.hidden = true;
          }
        }
      },
    });

    const capexFundingSel = document.getElementById("capex-edit-funding-source");
    if (capexFundingSel) {
      capexFundingSel.addEventListener("change", () => {
        syncCapexDialogFundingFields();
      });
    }
    const capexOriginSel = document.getElementById("capex-edit-origin");
    if (capexOriginSel) {
      capexOriginSel.addEventListener("change", () => {
        syncCapexDialogFundingFields();
      });
    }

    const capexForm = document.getElementById("capex-edit-form");
    if (capexForm) {
      const onCapexFieldChanged = () => {
        const recInp = document.getElementById("capex-edit-recurrence");
        const endWrap = document.getElementById("capex-edit-end-year-wrap");
        const recVal = Number(recInp?.value || 0);
        if (endWrap) {
          endWrap.hidden = !(Number.isFinite(recVal) && recVal >= 1);
        }
        syncCapexFormSaveButtonState();
      };
      capexForm.addEventListener("input", onCapexFieldChanged);
      capexForm.addEventListener("change", onCapexFieldChanged);

      capexForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        const editId = String(document.getElementById("capex-edit-id")?.value || "").trim();
        const expVerRaw = String(
          document.getElementById("capex-expected-version")?.value || ""
        ).trim();
        const name = String(document.getElementById("capex-edit-name")?.value || "").trim();
        const originType = String(
          document.getElementById("capex-edit-origin")?.value || "planned_future"
        );
        const fundingSource =
          String(document.getElementById("capex-edit-funding-source")?.value || "standard") ===
          "qcd"
            ? "qcd"
            : "standard";
        const ownerVal =
          fundingSource === "qcd" &&
          String(document.getElementById("capex-edit-owner")?.value || "person_1") === "person_2"
            ? "person_2"
            : "person_1";
        const fundingAcctRaw = String(
          document.getElementById("capex-edit-funding-account")?.value || ""
        ).trim();
        const fundingAccountId =
          fundingSource === "standard" && fundingAcctRaw !== "" ? Number(fundingAcctRaw) : null;
        const costRaw = String(document.getElementById("capex-edit-cost")?.value ?? "").trim();
        const targetDateRaw = String(
          document.getElementById("capex-edit-target-date")?.value ?? ""
        ).trim();
        const createdDateRaw = String(
          document.getElementById("capex-edit-created-date")?.value ?? ""
        ).trim();
        const recRaw = String(
          document.getElementById("capex-edit-recurrence")?.value ?? "0"
        ).trim();
        const deltaRaw = String(
          document.getElementById("capex-edit-ongoing-delta")?.value ?? "0"
        ).trim();
        const endYrRaw = String(
          document.getElementById("capex-edit-end-year")?.value ?? ""
        ).trim();
        const notes = String(document.getElementById("capex-edit-notes")?.value || "").trim();
        const isRetired = Boolean(document.getElementById("capex-edit-paused")?.checked);

        const costValNum = Number(costRaw);
        if (
          !name ||
          costRaw === "" ||
          !Number.isFinite(costValNum) ||
          Math.abs(costValNum) < 0.005 ||
          !/^\d{4}-\d{2}-\d{2}$/.test(targetDateRaw)
        ) {
          showFormError(capexForm, "Enter an item name, non-zero cost or proceeds, and purchase date.");
          return;
        }
        if (
          originType === "planned_future" &&
          fundingSource === "standard" &&
          createdDateRaw &&
          /^\d{4}-\d{2}-\d{2}$/.test(createdDateRaw) &&
          createdDateRaw > targetDateRaw
        ) {
          showFormError(
            capexForm,
            `Saving start date (${createdDateRaw}) cannot be after the purchase date (${targetDateRaw}).`
          );
          return;
        }
        const startYrNum = Number(targetDateRaw.slice(0, 4)) || 0;
        const schedChk = WC.domain.validateCapexScheduleFields({
          recurrenceRaw: recRaw,
          endYearRaw: endYrRaw,
          purchaseYear: startYrNum,
          recurrenceLabel: "Repeat every",
        });
        if (!schedChk.ok) {
          showFormError(capexForm, schedChk.error);
          return;
        }
        const recYearsNum = schedChk.recurrenceYears;
        const effectiveEndYear = schedChk.endYear;

        const payload = {
          name,
          origin_type: originType,
          funding_source: fundingSource,
          owner: ownerVal,
          funding_account_id: fundingAccountId,
          cost: costValNum,
          start_year: startYrNum,
          target_date: targetDateRaw,
          recurrence_years: recYearsNum,
          ongoing_annual_spend_delta: Number(deltaRaw || 0),
          end_year: effectiveEndYear,
          max_cycles: null,
          notes,
          is_retired: isRetired,
        };
        if (originType === "planned_future" && fundingSource === "standard" && createdDateRaw) {
          payload.created_date = createdDateRaw;
        }

        try {
          if (editId) {
            if (expVerRaw) payload.expected_version = Number(expVerRaw);
            await withGlobalBusy("Saving big purchase changes…", async () => {
              await WC.api.request(`/api/capex/${encodeURIComponent(editId)}`, {
                method: "PATCH",
                body: JSON.stringify(payload),
              });
              if (fundingAccountId) S.LAST_USED_FUNDING_ACCOUNT_ID = String(fundingAccountId);
              S.CAPEX_ACCORDION_OPEN = true;
              closeFormDialog(capexForm);
              await refreshAfterCapexMutation({ resetDirtyForms: true });
              showNotice(`Saved "${name}".`, false);
            });
          } else {
            await withGlobalBusy("Adding big purchase item…", async () => {
              await WC.api.request("/api/capex", {
                method: "POST",
                body: JSON.stringify(payload),
              });
              if (fundingAccountId) S.LAST_USED_FUNDING_ACCOUNT_ID = String(fundingAccountId);
              S.CAPEX_ACCORDION_OPEN = true;
              closeFormDialog(capexForm);
              await refreshAfterCapexMutation({ resetDirtyForms: true });
              showNotice(`Added "${name}" to big purchases.`, false);
            });
          }
        } catch (err) {
          const msg = (err && (err.userMessage || err.message)) || String(err);
          showFormError(capexForm, msg);
          if (err && err.status === 409) {
            await refreshAfterCapexMutation({ resetDirtyForms: true });
          }
        }
      });
    }

    const delCapexFromDialogBtn = document.getElementById("btn-delete-capex-from-dialog");
    if (delCapexFromDialogBtn) {
      delCapexFromDialogBtn.addEventListener(
        "click",
        runUiAsync(async () => {
          const editId = String(document.getElementById("capex-edit-id")?.value || "").trim();
          const itemName =
            String(document.getElementById("capex-edit-name")?.value || "").trim() ||
            "this item";
          if (!editId) return;
          const expVerRaw = String(
            document.getElementById("capex-expected-version")?.value || ""
          ).trim();
          const itemObj = (WC.state.payload?.widgets?.capex_register?.items || []).find(
            (it) => String(it.id) === editId
          );
          const expVer = expVerRaw ? Number(expVerRaw) : itemObj?.version;
          await deleteCapexItemWithConfirm({
            itemId: editId,
            itemName,
            expectedVersion: expVer,
            closeDialog: true,
          });
        })
      );
    }
  }

  Object.assign(P, {
    resolveProjectionRetirementTimeline,
    renderScorecardTableHtml,
    formatBeneficiaryRuleLabel,
    renderBeneficiaryScheduleAccordionHtml,
    renderDecumulationSection,
    getEligibleCapexFundingAccounts,
    computeImpliedEndYearFromLegacyMaxCycles,
    openAddCapexDialog,
    openEditCapexDialogById,
    refreshAfterCapexMutation,
    deleteCapexItemWithConfirm,
    completeCapexItemById,
    renderCapexSection,
    renderUnconfiguredProfileBannerHtml,
    renderGrid,
    syncCapexFormSaveButtonState,
    syncCapexDialogFundingFields,
    bindCapexDialogHandlers,
  });
})();
