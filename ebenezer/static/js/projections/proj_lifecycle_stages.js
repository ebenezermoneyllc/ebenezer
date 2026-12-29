/**
 * Ebenezer Money Projections 5-Stage Life-Cycle & Calculators (`projections/proj_lifecycle_stages.js`)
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

  const ORIGIN_TYPE_LABELS = {
    planned_future: "Planned",
    pre_existing_asset: "Already owned",
    register_linked: "From account register",
  };

  function isNominalDollarsMode(state) {
    const src = state || WC.state.payload;
    return String(src?.user_profile?.projection_dollars_mode || "real").toLowerCase() === "nominal";
  }

  function getActiveDecumulationView(dec, state) {
    const d = dec || {};
    const src = state || WC.state.payload;
    const isNom = isNominalDollarsMode(src);
    const cone =
      (isNom ? d.nominal_retirement_wealth_cone : d.retirement_wealth_cone) ||
      d.retirement_wealth_cone ||
      {};
    const hasNaiveCone = Boolean(
      d.naive_retirement_wealth_cone || d.nominal_naive_retirement_wealth_cone
    );
    const naiveCone =
      (isNom ? d.nominal_naive_retirement_wealth_cone : d.naive_retirement_wealth_cone) ||
      d.naive_retirement_wealth_cone ||
      cone;
    const retYears =
      Array.isArray(cone?.spending_years) && cone.spending_years.length > 0
        ? cone.spending_years.map(Number)
        : null;
    const rawRetStart =
      retYears && retYears.length > 0
        ? retYears[0]
        : (d.retirement_year_1?.year ?? cone?.years?.[0] ?? null);
    return {
      isNominal: isNom,
      trajectory: (isNom ? d.nominal_trajectory : d.trajectory) || d.trajectory || [],
      naiveTrajectory:
        (isNom ? d.nominal_naive_trajectory : d.naive_trajectory) ||
        d.naive_trajectory ||
        [],
      cone,
      hasNaiveCone,
      naiveCone,
      summary: (isNom ? d.nominal_summary : d.summary) || d.summary || {},
      sorr: (isNom ? d.nominal_sorr_scenarios : d.sorr_scenarios) || d.sorr_scenarios || {},
      beneficiarySchedules:
        (isNom ? d.nominal_beneficiary_account_schedules : d.beneficiary_account_schedules) ||
        d.beneficiary_account_schedules ||
        [],
      cashFlow: src?.widgets?.cash_flow_run_rate || {},
      capexRegister: src?.widgets?.capex_register || {},
      timeToFi: src?.widgets?.lifecycle_telemetry?.accumulation_calculators?.time_to_fi || {},
      solvedPlan:
        src?.widgets?.lifecycle_telemetry?.solved_retirement_plan ||
        src?.solved_retirement_plan ||
        d.solved_retirement_plan ||
        null,
      userProfile: src?.user_profile || {},
      retirementYears: retYears,
      retirementStartYear:
        rawRetStart !== null && rawRetStart !== undefined ? Number(rawRetStart) : null,
    };
  }

  function renderFiSpendingBreakdownPopoverHtml({
    buttonId = "btn-fi-spending-info",
    popoverId = "fi-spending-breakdown-popover",
    state = null,
    annualSpendingOverride = null,
  } = {}) {
    const src = state || WC.state.payload || {};
    const cf = src.widgets?.cash_flow_run_rate || {};
    const lc = src.widgets?.lifecycle_telemetry || {};
    const tfi = lc.accumulation_calculators?.time_to_fi || {};
    const prof = src.user_profile || {};
    const solvedPlan = lc.solved_retirement_plan || src.solved_retirement_plan || null;

    const tfiSpend = Number(
      annualSpendingOverride ?? tfi.annual_spending ?? cf.true_normalized_annual_run_rate ?? 0
    );
    const bigReserve = Math.max(0, Number(cf.amortized_capex_annual || 0));
    const ongoingDelta = Number(cf.active_ongoing_spend_delta || 0);
    const retSpendMode = String(prof.retirement_spend_mode || "match_current");
    const committedLoanTransfers = Math.max(
      0,
      Number(cf.debt_service_12m?.committed_loan_transfers_12m || 0)
    );
    const coreSpend = Number(cf.core_annual_spend || 0);
    const normRunRate = Number(
      cf.true_normalized_annual_run_rate ?? coreSpend + bigReserve + ongoingDelta
    );
    const overviewTotal = normRunRate + committedLoanTransfers;
    const isSolveSpend = Boolean(
      solvedPlan && solvedPlan.active && solvedPlan.mode === "solve_spend"
    );

    const rows = [];
    let modeNoteHtml = "";
    if (isSolveSpend) {
      const baseSolved = Number(
        solvedPlan.solved_base_budget ?? Math.max(0, tfiSpend - bigReserve - ongoingDelta)
      );
      rows.push({
        label: "Solved retirement base budget",
        value: `${fmtCurrency(baseSolved)}/yr`,
      });
      rows.push({
        label: "Annualized big-purchases reserve",
        value: `${fmtCurrency(bigReserve)}/yr`,
      });
      if (Math.abs(ongoingDelta) >= 0.5) {
        rows.push({
          label: "Ongoing purchase changes",
          value: `${fmtSignedCurrency(ongoingDelta)}/yr`,
        });
      }
      modeNoteHtml = `In <strong>Withdrawal rate → spend</strong> mode, Target FI reflects your projected retirement portfolio at your target withdrawal rate; Overview's <strong>Normalized annual outflows</strong> (${fmtCurrency(
        overviewTotal
      )}/yr) tracks today's current spending.`;
    } else if (retSpendMode === "planned_budget") {
      const plannedBase = Math.max(0, Number(prof.planned_retirement_spend || 0));
      rows.push({
        label: "Planned retirement budget",
        value: `${fmtCurrency(plannedBase)}/yr`,
      });
      rows.push({
        label: "Annualized big-purchases reserve",
        value: `${fmtCurrency(bigReserve)}/yr`,
      });
      if (Math.abs(ongoingDelta) >= 0.5) {
        rows.push({
          label: "Ongoing purchase changes",
          value: `${fmtSignedCurrency(ongoingDelta)}/yr`,
        });
      }
      modeNoteHtml = `Uses your <strong>Planned retirement budget</strong> from Settings plus the annualized big-purchases reserve instead of today's Core living expenses (${fmtCurrency(
        coreSpend
      )}/yr) and Overview's <strong>Normalized annual outflows</strong> (${fmtCurrency(
        overviewTotal
      )}/yr).`;
    } else {
      const tempDebtRemoved = Math.max(0, normRunRate - tfiSpend);
      rows.push({
        label: "Core living expenses",
        value: `${fmtCurrency(coreSpend)}/yr`,
      });
      rows.push({
        label: "Annualized big-purchases reserve",
        value: `${fmtCurrency(bigReserve)}/yr`,
      });
      if (Math.abs(ongoingDelta) >= 0.5) {
        rows.push({
          label: "Ongoing purchase changes",
          value: `${fmtSignedCurrency(ongoingDelta)}/yr`,
        });
      }
      if (tempDebtRemoved >= 0.5) {
        rows.push({
          label: "Temporary loan interest removed",
          value: `-${fmtCurrency(tempDebtRemoved)}/yr`,
        });
      }
      if (committedLoanTransfers >= 0.5 || tempDebtRemoved >= 0.5) {
        modeNoteHtml = `Overview's <strong>Normalized annual outflows</strong> (${fmtCurrency(
          overviewTotal
        )}/yr) also includes ${fmtCurrency(
          committedLoanTransfers
        )}/yr in committed loan payments (and ${fmtCurrency(
          tempDebtRemoved
        )}/yr in temporary loan interest) that pay off before retirement and are excluded from your Target FI nest egg.`;
      } else {
        modeNoteHtml = `Matches Overview's <strong>Normalized annual outflows</strong> (${fmtCurrency(
          overviewTotal
        )}/yr) with no temporary loan payments ending before retirement.`;
      }
    }
    rows.push({
      label: "Modeled FI spending",
      value: `${fmtCurrency(tfiSpend)}/yr`,
      bold: true,
    });

    const rowsHtml = rows
      .map(
        (r) =>
          `<div class="app-freshness-row"><span>${escapeHtml(r.label)}</span><strong>${escapeHtml(
            r.value
          )}</strong></div>`
      )
      .join("");

    return `
      <button
        type="button"
        class="info-popover-btn"
        id="${escapeHtml(buttonId)}"
        popovertarget="${escapeHtml(popoverId)}"
        aria-label="How Time-to-FI annual spending is calculated"
      >ⓘ</button>
      <div
        id="${escapeHtml(popoverId)}"
        popover="auto"
        class="eb-popover"
        role="dialog"
        aria-label="Time-to-FI annual spending breakdown"
      >
        <strong>How Time-to-FI Annual Spending Is Calculated</strong>
        <div class="app-freshness-list">${rowsHtml}</div>
        <p style="margin-top:0.45rem;">${modeNoteHtml}</p>
        <p class="field-hint" style="margin-top:0.35rem;">Time-to-FI keeps the ${fmtCurrency(
          bigReserve
        )}/yr annualized big-purchases reserve in its steady target, whereas the Retirement Scorecard below removes that reserve from ordinary years and schedules actual due-year purchases.</p>
      </div>
    `;
  }

  function formatReturnStressInline(hcLabel) {
    const clean = String(hcLabel || "0%").trim();
    if (!clean || clean === "0%") return "no return stress";
    if (clean.endsWith(" rel")) {
      return `${clean.replace(" rel", "")} CAGR stress`;
    }
    return `${clean}/yr return stress`;
  }

  function syncProfileSpendingPolicyDefault(state) {
    const src = state || WC.state.payload;
    const rawPol = String(src?.user_profile?.spending_policy || "fixed")
      .trim()
      .toLowerCase();
    const normPol = rawPol === "dynamic" ? "dynamic" : "fixed";
    if (normPol !== S.LAST_PROFILE_SPENDING_POLICY) {
      S.SWR_MATRIX_POLICY_OVERRIDE = null;
      S.LAST_PROFILE_SPENDING_POLICY = normPol;
    }
    return normPol;
  }

  function resolveActiveSwrMatrixPolicy(mat, state) {
    const profPol = syncProfileSpendingPolicyDefault(state);
    if (S.SWR_MATRIX_POLICY_OVERRIDE === "dynamic" || S.SWR_MATRIX_POLICY_OVERRIDE === "fixed") {
      return S.SWR_MATRIX_POLICY_OVERRIDE;
    }
    return String(mat?.spending_policy || profPol || "fixed").toLowerCase() === "dynamic"
      ? "dynamic"
      : "fixed";
  }

  function renderSwrMatrixPolicyToggleHtml(activeSwrPolicy) {
    const isFixed = activeSwrPolicy !== "dynamic";
    return `
      <div class="pill-group" role="group" aria-label="Withdrawal rule">
        <button type="button" class="pill-btn ${
          isFixed ? "is-active" : ""
        }" data-swr-matrix-policy="fixed" aria-pressed="${
          isFixed ? "true" : "false"
        }">Fixed Real</button>
        <button type="button" class="pill-btn ${
          !isFixed ? "is-active" : ""
        }" data-swr-matrix-policy="dynamic" aria-pressed="${
          !isFixed ? "true" : "false"
        }">Flexible</button>
      </div>
    `;
  }

  function formatSwrProvenanceInline(mat, activeSwrPolicy) {
    if (!mat) return "";
    const pol = activeSwrPolicy === "dynamic" ? "dynamic" : "fixed";
    const rawFloor = Number(mat.guardrail_params?.withdrawal_floor_pct ?? 90);
    const floorStr = Number.isFinite(rawFloor)
      ? rawFloor % 1 === 0
        ? String(rawFloor)
        : rawFloor.toFixed(1)
      : "90";
    const ruleLbl = pol === "dynamic" ? `Flexible (${escapeHtml(floorStr)}% floor)` : "Fixed real";
    const nomPct = fmtPct(mat.assumed_nominal_cagr_pct, 1);
    const realPct = fmtPct(mat.assumed_real_return_pct, 1);
    const volPct = fmtPct(mat.assumed_volatility_pct, 1);
    const basisLbl = escapeHtml(mat.assumed_basis_label || "Classic 60/40");
    const stressLbl = escapeHtml(formatReturnStressInline(mat.applied_return_haircut_label));
    return `(${ruleLbl} · ${nomPct} nominal · ${realPct} real · ${volPct} σ · ${basisLbl} · ${stressLbl})`;
  }

  function formatBadgeProvenanceInline(b, fallbackLabel) {
    if (!b) return "";
    const nomPct = fmtPct(b.effective_projection_cagr_pct, 1);
    const realPct = fmtPct(b.effective_real_return_pct, 1);
    const volPct = fmtPct(b.historical_volatility_sigma_pct, 1);
    const basisLbl = escapeHtml(b.basis_label || fallbackLabel || "Classic 60/40");
    const stressLbl = escapeHtml(formatReturnStressInline(b.applied_return_haircut_label));
    return `(${nomPct} nominal · ${realPct} real · ${volPct} σ · ${basisLbl} · ${stressLbl})`;
  }

  function formatYearsReadout(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return "—";
    return n % 1 === 0 ? String(n) : n.toFixed(1);
  }

  function renderAccumulationCalculatorsBlock(acc, activeStage, state) {
    if (!acc) return "";
    const tfi = acc.time_to_fi || {};
    const isNom = isNominalDollarsMode(state);
    const cone =
      (isNom ? acc.nominal_projected_wealth_cone : acc.projected_wealth_cone) ||
      acc.projected_wealth_cone ||
      {};
    const modeLabel = isNom ? "Future Nominal $" : "Today's Real $";
    const swrMat = acc.swr_readiness_matrix || {};
    const showSwrReadiness = Number(activeStage) === 2;

    const targetFiPositive = Number(tfi.target_fi_number || 0) > 0;
    const medYrsText = !targetFiPositive
      ? "—"
      : tfi.already_fi || tfi.median_years_to_fi === 0
      ? "Reached"
      : tfi.median_years_to_fi !== null && tfi.median_years_to_fi !== undefined
      ? `${formatYearsReadout(tfi.median_years_to_fi)} yrs`
      : "45+ yrs";
    const estRetWealth = cone.estimated_retirement_wealth ?? tfi.estimated_retirement_wealth ?? 0;

    let swrSectionHtml = "";
    if (showSwrReadiness) {
      const activeSwrPolicy = resolveActiveSwrMatrixPolicy(swrMat, state);
      const activeSwrRows =
        activeSwrPolicy === "dynamic"
          ? swrMat.dynamic_rows || swrMat.rows || []
          : swrMat.fixed_rows || swrMat.rows || [];
      const durations = swrMat.durations || [20, 30, 40];
      const durHeaders = durations.map((d) => `<th class="num-col">${d}-yr horizon</th>`).join("");
      const swrRowsHtml = activeSwrRows
        .map((r) => {
          const survCells = durations
            .map((d) => {
              const pctVal = Number((r.survival_by_duration || {})[String(d)] ?? 0);
              const cls = pctVal >= 90 ? "text-green" : pctVal < 75 ? "text-red" : "";
              return `<td class="num-col ${cls}">${fmtPct(pctVal, 1)}</td>`;
            })
            .join("");
          return `
            <tr>
              <th scope="row">${fmtPct(r.swr_pct, 1)}</th>
              <td class="num-col">${fmtCurrency(r.annual_spending_supported)}/yr</td>
              ${survCells}
            </tr>
          `;
        })
        .join("");

      const profForSwr = state?.user_profile || WC.state.payload?.user_profile || {};
      const hasGuaranteedIncome =
        Math.max(0, Number(profForSwr.ss_annual_fra || 0)) +
          (profForSwr.has_partner ? Math.max(0, Number(profForSwr.spouse_ss_annual_fra || 0)) : 0) +
          Math.max(0, Number(profForSwr.pension_annual || 0)) +
          (profForSwr.has_partner ? Math.max(0, Number(profForSwr.spouse_pension_annual || 0)) : 0) >
        0;
      const unfundedStage2Msg = hasGuaranteedIncome
        ? "$0 liquid investment portfolio — this matrix tests withdrawal rates on invested accounts; your guaranteed Social Security or pension income is modeled in the full-lifetime plan below"
        : "No funded accounts yet — add account balances on Accounts or load demo data";

      swrSectionHtml = `
        <div class="sub-card-section" data-stage-calculator="stage2-swr-matrix">
          <div class="sub-card-head">
            <div>
              <h3>Safe Withdrawal Rate Readiness Table${isNom ? " (Today's Real $)" : ""}</h3>
              <p class="field-hint" data-provenance="stage2-swr">${
                swrMat.is_unfunded
                  ? `${unfundedStage2Msg} · Assumed ${formatSwrProvenanceInline(
                      swrMat,
                      activeSwrPolicy
                    )}`
                  : `Based on projected ${fmtCurrency(
                      swrMat.basis_wealth
                    )} portfolio (Today's Real $) · Assumed ${formatSwrProvenanceInline(
                      swrMat,
                      activeSwrPolicy
                    )}`
              }</p>
            </div>
            <div class="chart-controls-inline stage-calc-toolbar">
              ${renderSwrMatrixPolicyToggleHtml(activeSwrPolicy)}
            </div>
          </div>
          <div tabindex="0" role="region" aria-label="Safe withdrawal rate readiness table" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Withdrawal rate</th>
                  <th class="num-col">Spending supported</th>
                  ${durHeaders}
                </tr>
              </thead>
              <tbody>${swrRowsHtml}</tbody>
            </table>
          </div>
        </div>
      `;
    }

    const solvedPlan =
      state?.widgets?.lifecycle_telemetry?.solved_retirement_plan ||
      state?.solved_retirement_plan ||
      null;
    let planningAnnotationHtml = "";
    if (solvedPlan && solvedPlan.active) {
      const hasPart = Boolean(
        state?.widgets?.decumulation_tax_projection?.two_person_context?.has_partner ??
          state?.user_profile?.has_partner
      );
      if (solvedPlan.mode === "solve_age") {
        const tgtSpendDisp = isNom
          ? Number(
              solvedPlan.nominal_target_annual_spending ??
                solvedPlan.target_annual_spending ??
                0
            )
          : Number(solvedPlan.target_annual_spending ?? 0);
        const tgtFiDisp = isNom
          ? Number(solvedPlan.nominal_target_fi_number ?? solvedPlan.target_fi_number ?? 0)
          : Number(solvedPlan.target_fi_number ?? 0);
        const ageSummary =
          hasPart &&
          solvedPlan.solved_spouse_retirement_age !== null &&
          solvedPlan.solved_spouse_retirement_age !== undefined
            ? `Ages ${solvedPlan.solved_retirement_age} / ${solvedPlan.solved_spouse_retirement_age}`
            : `Age ${solvedPlan.solved_retirement_age}`;
        let summaryBodyHtml = "";
        if (solvedPlan.already_fi) {
          summaryBodyHtml = `<span><strong>Solved Retirement Age (${escapeHtml(
            modeLabel
          )}):</strong> Portfolio already meets your ${fmtCurrency(
            tgtSpendDisp
          )}/yr spending target (${fmtCurrency(tgtFiDisp)} nest egg at ${fmtPct(
            solvedPlan.swr_target_pct,
            1
          )} withdrawal rate) — <strong>${escapeHtml(ageSummary)} (${
            solvedPlan.solved_retirement_year
          })</strong>.</span>`;
        } else if (solvedPlan.fi_reachable_within_45y) {
          const p90Part = solvedPlan.p90_retirement_age
            ? ` (90th pct: Age ${solvedPlan.p90_retirement_age})`
            : "";
          summaryBodyHtml = `<span><strong>Solved Retirement Age (${escapeHtml(
            modeLabel
          )}):</strong> <strong>${escapeHtml(ageSummary)} (${
            solvedPlan.solved_retirement_year
          })</strong> — median ${formatYearsReadout(solvedPlan.median_years_to_fi)} yrs${escapeHtml(
            p90Part
          )} for ${fmtCurrency(tgtSpendDisp)}/yr target spending (${fmtCurrency(
            tgtFiDisp
          )} nest egg at ${fmtPct(solvedPlan.swr_target_pct, 1)}).</span>`;
        } else {
          summaryBodyHtml = `<span><strong>Solved Retirement Age (${escapeHtml(
            modeLabel
          )}):</strong> Target FI (${fmtCurrency(tgtFiDisp)} for ${fmtCurrency(
            tgtSpendDisp
          )}/yr) exceeds 45 years — retirement clamped to <strong>${escapeHtml(ageSummary)} (${
            solvedPlan.solved_retirement_year
          })</strong>.</span>`;
        }
        planningAnnotationHtml = `
          <div class="cashflow-provenance-banner" id="fi-planning-mode-annotation" data-planning-mode="solve_age" role="status">
            ${summaryBodyHtml}
            <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Change mode in Settings</button>
          </div>
        `;
      } else if (solvedPlan.mode === "solve_spend") {
        const medSp = isNom
          ? Number(
              solvedPlan.nominal_solved_annual_spending ?? solvedPlan.solved_annual_spending ?? 0
            )
          : Number(solvedPlan.solved_annual_spending ?? 0);
        const p25Sp = isNom
          ? Number(solvedPlan.nominal_p25_annual_spending ?? solvedPlan.p25_annual_spending ?? 0)
          : Number(solvedPlan.p25_annual_spending ?? 0);
        const p75Sp = isNom
          ? Number(solvedPlan.nominal_p75_annual_spending ?? solvedPlan.p75_annual_spending ?? 0)
          : Number(solvedPlan.p75_annual_spending ?? 0);
        const p10Sp = isNom
          ? Number(solvedPlan.nominal_p10_annual_spending ?? solvedPlan.p10_annual_spending ?? 0)
          : Number(solvedPlan.p10_annual_spending ?? 0);
        const ageSummary =
          hasPart &&
          solvedPlan.spouse_retirement_age !== null &&
          solvedPlan.spouse_retirement_age !== undefined
            ? `Ages ${solvedPlan.retirement_age} / ${solvedPlan.spouse_retirement_age}`
            : `Age ${solvedPlan.retirement_age}`;
        planningAnnotationHtml = `
          <div class="cashflow-provenance-banner" id="fi-planning-mode-annotation" data-planning-mode="solve_spend" role="status">
            <span><strong>Achievable Retirement Spending at ${escapeHtml(ageSummary)} (${
          solvedPlan.retirement_year
        }, ${escapeHtml(modeLabel)}):</strong> <strong>${fmtCurrency(
          medSp
        )}/yr</strong> median · 25th–75th pct: <strong>${fmtCurrency(p25Sp)} – ${fmtCurrency(
          p75Sp
        )}/yr</strong> · 10th pct: <strong>${fmtCurrency(p10Sp)}/yr</strong> (at ${fmtPct(
          solvedPlan.swr_target_pct,
          1
        )} withdrawal rate).</span>
            <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Change mode in Settings</button>
          </div>
        `;
      }
    }

    const fiSpendingPopoverHtml = renderFiSpendingBreakdownPopoverHtml({
      buttonId: "btn-fi-spending-info",
      popoverId: "fi-spending-breakdown-popover",
      state,
    });
    const tfiDisplaySpend = Number(
      tfi.annual_spending ?? state?.widgets?.cash_flow_run_rate?.true_normalized_annual_run_rate ?? 0
    );

    return `
      <div class="sub-card-section">
        ${planningAnnotationHtml}
        <div class="sub-card-head">
          <div>
            <div class="field-label-row">
              <h3>Time-to-FI &amp; Projected Accumulation Projection Cone (${escapeHtml(modeLabel)})</h3>
              ${fiSpendingPopoverHtml}
            </div>
            <p class="field-hint">Median Time to FI: <strong>${escapeHtml(
              medYrsText
            )}</strong> · FI by retirement: <strong>${
      targetFiPositive ? fmtPct(tfi.prob_fi_by_retirement_pct, 1) : "—"
    }</strong> · Modeled FI spending: <strong>${fmtCurrency(
      tfiDisplaySpend
    )}/yr</strong> · At retirement: <strong>${fmtCurrency(
      estRetWealth
    )}</strong> · Median projected portfolio: <strong>${fmtCurrency(
      cone.median_final_balance
    )}</strong> (10th–90th: ${fmtCurrency(cone.p10_final_balance)} – ${fmtCurrency(
      cone.p90_final_balance
    )})</p>
            <p class="field-hint">Models continuous working savings to measure when your portfolio reaches Target FI (independent of your scheduled retirement age in Settings).</p>
          </div>
          <span class="freshness-badge">${cone.horizon_years || 10}-year savings projection</span>
        </div>
        <div class="accum-dual-grid" id="accum-dual-grid">
          <div class="accum-dual-panel">
            <h4 class="mosaic-panel-title" id="accum-cone-title">Accumulation Projection Cone (${escapeHtml(
              modeLabel
            )})</h4>
            <div id="accum-wealth-cone-chart" class="plotly-chart-host" role="img" aria-label="Projected accumulation projection cone"></div>
          </div>
          <div class="accum-dual-panel">
            <h4 class="mosaic-panel-title" id="accum-hist-title">Years to Reach FI</h4>
            <div id="accum-fi-hist-chart" class="plotly-chart-host" role="img" aria-label="Years to reach financial independence histogram"></div>
            <p id="accum-fi-hist-note" class="accum-hist-note field-hint" hidden></p>
          </div>
        </div>
      </div>
      ${swrSectionHtml}
    `;
  }

  function renderBreakevenR0InlineHtml(s, retProvenance) {
    const marginVal = Number(s.survival_cushion_pct);
    const marginCls = marginVal >= 0 ? "text-green" : "text-red";
    const marginSign = marginVal >= 0 ? "+" : "";
    const surchargeVal = Number(s.volatility_surcharge_pct);
    const surchargeSign = surchargeVal >= 0 ? "+" : "";
    const inlineHtml = `Breakeven r₀: <strong>${fmtPct(
      s.zero_vol_breakeven_return_pct,
      1
    )}</strong> (vs. 95% hurdle: <strong class="${marginCls}">${marginSign}${fmtPct(
      marginVal,
      1
    )}</strong>) <button type="button" class="info-popover-btn" popovertarget="breakeven-r0-popover" aria-label="Zero-volatility breakeven return and 95% survival hurdle explanation">ⓘ</button>`;
    const basisLbl = escapeHtml(retProvenance.assumed_basis_label);
    const policyText =
      s.evaluated_spending_policy === "dynamic"
        ? `Flexible (${fmtPct(s.evaluated_withdrawal_floor_pct ?? 90, 0)} floor)`
        : "Fixed real";
    const inflowText =
      Number(s.scheduled_peak_inflow_annual || 0) > 0
        ? " · incl. scheduled Social Security/pension"
        : "";
    const hcSuffix =
      retProvenance.applied_return_haircut_label &&
      retProvenance.applied_return_haircut_label !== "0%"
        ? ` · ${escapeHtml(retProvenance.applied_return_haircut_label)} stress`
        : "";
    const assumedRetDetail =
      retProvenance.assumed_nominal_cagr_pct !== undefined &&
      retProvenance.assumed_inflation_pct !== undefined
        ? `${fmtPct(retProvenance.assumed_nominal_cagr_pct, 1)} nominal at ${fmtPct(
            retProvenance.assumed_inflation_pct,
            1
          )} inflation · ${basisLbl}${hcSuffix}`
        : `${basisLbl}${hcSuffix}`;
    const evalBasisNum = Number(s.evaluated_initial_balance || 0);
    const evalBasisDesc =
      s.evaluated_basis_type === "target_fi"
        ? `Target FI nest egg (${fmtCurrency(evalBasisNum)})`
        : `Current liquid portfolio (${fmtCurrency(evalBasisNum)})`;
    const popoverHtml = `
      <div
        id="breakeven-r0-popover"
        popover="auto"
        class="eb-popover"
        aria-label="Breakeven return and sequence risk hurdle details"
      >
        <strong>Zero-Volatility Breakeven (<code>r₀</code>) &amp; Sequence-Risk Hurdle</strong>
        <ul style="margin:0.4rem 0 0;padding-inline-start:1.1rem;display:grid;gap:0.22rem;">
          <li><strong>Starting portfolio basis:</strong> ${evalBasisDesc}</li>
          <li><strong>Evaluated withdrawal &amp; horizon:</strong> ${fmtPct(
            s.evaluated_swr_pct,
            1
          )}/yr initial over ${Number(s.evaluated_horizon_years)} yrs (${policyText}${inflowText})</li>
          <li><strong>Zero-volatility breakeven (<code>r₀</code>):</strong> ${fmtPct(
            s.zero_vol_breakeven_return_pct,
            1
          )} real/yr</li>
          <li><strong>Volatility sequence surcharge:</strong> ${surchargeSign}${fmtPct(
            surchargeVal,
            1
          )}/yr (at ${fmtPct(retProvenance.assumed_volatility_pct, 1)} σ)</li>
          <li><strong>Required 95% survival hurdle:</strong> ${fmtPct(
            s.required_95_hurdle_pct,
            1
          )} real/yr</li>
          <li><strong>Assumed retirement real return:</strong> ${fmtPct(
            retProvenance.assumed_real_return_pct,
            1
          )}/yr (${assumedRetDetail})</li>
          <li><strong>Margin vs. 95% hurdle:</strong> <strong class="${marginCls}">${marginSign}${fmtPct(
      marginVal,
      1
    )}/yr</strong></li>
        </ul>
        <p style="margin:0.4rem 0 0;">
          <code>r₀</code> is the exact annual real return a 0%-volatility TIPS ladder needs for principal and interest to fund that withdrawal rate across your horizon without running out. Fluctuating portfolios require a higher real return (95% hurdle) because selling shares during bear markets locks in permanent losses.
        </p>
        <div class="button-row" style="margin-top:0.5rem;">
          <button type="button" class="btn btn-sm" data-open-guide="why-volatility-hurts-withdrawals-stocks-vs-tips">Read guide: Stocks vs. TIPS Ladder →</button>
        </div>
      </div>
    `;
    return { inlineHtml, popoverHtml };
  }

  function renderYtdTaxActionTrackerHtml(lc, { isTopOfCard = false } = {}) {
    const tracker = lc?.ytd_tax_action_tracker;
    if (!tracker || !tracker.visible) {
      return "";
    }
    const yr = Number(tracker.year || Number(WC.fmt.todayIsoLocal().slice(0, 4)));
    const warnings = Array.isArray(tracker.warnings) ? tracker.warnings : [];
    const items = Array.isArray(tracker.items) ? tracker.items : [];

    const warningsHtml =
      warnings.length > 0
        ? warnings
            .map(
              (w) =>
                `<div class="ytd-tax-warning-banner" role="status">${escapeHtml(w)}</div>`
            )
            .join("")
        : "";

    const itemsHtml = items
      .map((it) => {
        const pctVal = Math.max(0, Math.min(100, Number(it.progress_pct || 0)));
        const isDone = Boolean(it.is_complete);
        const isQcd = String(it.action_type || "") === "qcd";
        const barCls = [
          "ytd-tax-progress-bar",
          isDone ? "is-complete" : isQcd ? "is-qcd" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const statusBadge = isDone
          ? '<span class="badge-green">Satisfied</span>'
          : '<span class="badge-amber">In progress</span>';
        const drillSpec = String(it.drill_filter || "cat:rmd");
        const noteHtml = it.note
          ? `<div class="field-hint">${escapeHtml(it.note)}</div>`
          : "";
        return `
          <div class="ytd-tax-tracker-card" data-tax-tracker-item="${escapeHtml(it.id || "")}">
            <div class="ytd-tax-tracker-head">
              <span class="ytd-tax-tracker-title">${escapeHtml(it.title || "")}</span>
              <div class="ytd-tax-tracker-actions">
                ${statusBadge}
                <button
                  type="button"
                  class="btn btn-sm"
                  data-drill-tax-action="${escapeHtml(drillSpec)}"
                >View in Accounts →</button>
              </div>
            </div>
            <progress
              class="${barCls}"
              value="${pctVal}"
              max="100"
              aria-label="${escapeHtml(it.title || "Current-year distribution")} progress"
            ></progress>
            <div class="ytd-tax-item-summary">${escapeHtml(it.summary_text || "")}</div>
            ${noteHtml}
          </div>
        `;
      })
      .join("");

    const topStyleAttr = isTopOfCard ? ' style="border-top:0;padding-top:0;margin-top:0;"' : "";

    return `
      <section
        class="sub-card-section ytd-tax-tracker-section"
        id="ytd-tax-action-tracker"
        aria-labelledby="ytd-tax-tracker-heading"${topStyleAttr}
      >
        <div class="sub-card-head">
          <div>
            <h3 id="ytd-tax-tracker-heading">Current-Year Tax &amp; Distribution Progress (${yr})</h3>
            <p class="field-hint">Tracks year-to-date register withdrawals, direct IRA charitable gifts (QCDs), Roth conversions, and Rule 72(t) distributions per account owner.</p>
          </div>
        </div>
        ${warningsHtml}
        ${itemsHtml ? `<div class="ytd-tax-tracker-list">${itemsHtml}</div>` : ""}
      </section>
    `;
  }

  function renderStage3SeppAccordionHtml(s, state) {
    const profile = state?.user_profile || {};
    const seppMat = s?.sepp_matrix || {};
    const seppByKey = seppMat.by_key || {};
    const seppKey = `${S.STAGE3_SEPP_TABLE}:${S.STAGE3_SEPP_RATE}`;
    const activeSepp = seppByKey[seppKey] || Object.values(seppByKey)[0] || null;
    const seppMethodsHtml = activeSepp
      ? (activeSepp.methods || [])
          .map(
            (m) => `
              <tr class="${m.is_highest ? "is-active-row" : ""}">
                <th scope="row">${escapeHtml(m.name)}${
                m.is_highest ? ' <span class="badge-green">Highest</span>' : ""
              }</th>
                <td class="num-col"><strong>${fmtCurrency(m.annual_payout)}/yr</strong></td>
                <td class="num-col">${fmtCurrency(m.monthly_payout)}/mo</td>
                <td class="num-col">${
                  m.required_split_balance > 0 ? fmtCurrency(m.required_split_balance) : "—"
                }</td>
              </tr>
            `
          )
          .join("")
      : "";
    const seppOpenAttr = Boolean(profile.enable_sepp) ? "open" : "";

    return `
      <details class="eb-accordion stage-calc-section" id="sepp-accordion" data-stage-calculator="stage3-sepp-swr" ${seppOpenAttr}>
        <summary>
          <span>IRS Rule 72(t) Early Access Calculator</span>
          <span class="field-hint">${
            profile.enable_sepp
              ? `Active (${fmtCurrency(s?.sepp_max_annual_penalty_free)}/yr)`
              : `Optional pre-59½ access (up to ${fmtCurrency(s?.sepp_max_annual_penalty_free)}/yr)`
          }</span>
        </summary>
        <div class="eb-accordion-body">
          <div class="sub-card-head">
            <div>
              <div class="field-label-row">
                <p class="field-hint" style="margin:0;">${
                  seppMat.is_unfunded || !activeSepp || Number(seppMat.eval_balance || 0) <= 0
                    ? "Add a Traditional IRA or 401(k) balance on Accounts to calculate Rule 72(t) payouts."
                    : Array.isArray(seppMat.by_owner) && seppMat.by_owner.length > 0
                    ? seppMat.by_owner
                        .map((ow) => {
                          const owCalc =
                            (ow.by_key && ow.by_key[seppKey]) ||
                            (ow.by_key && Object.values(ow.by_key)[0]) ||
                            activeSepp;
                          return `<strong>${escapeHtml(ow.name)}:</strong> Age ${
                            ow.age
                          } · ${fmtCurrency(ow.balance)} Traditional · ${
                            owCalc.lock_in_years
                          }-yr lock-in through age ${owCalc.lock_in_end_age} (factor ${Number(
                            owCalc.life_expectancy_factor || 0
                          ).toFixed(1)}, max ${fmtCurrency(owCalc.max_annual_payout)}/yr)`;
                        })
                        .join(" &nbsp;·&nbsp; ") +
                      (seppMat.is_preview_age ? " (previewing early-retirement rules)" : "")
                    : `Age ${seppMat.eval_age} on ${fmtCurrency(
                        seppMat.eval_balance
                      )} Traditional balance${
                        seppMat.is_preview_age ? " (previewing early-retirement rules)" : ""
                      } · lock-in ${activeSepp.lock_in_years} yrs (until age ${
                        activeSepp.lock_in_end_age
                      }) · life factor ${Number(activeSepp.life_expectancy_factor || 0).toFixed(1)}`
                }</p>
                <button
                  type="button"
                  class="info-popover-btn"
                  id="btn-stage3-sepp-info"
                  popovertarget="stage3-sepp-popover"
                  aria-label="IRS Rule 72(t) SEPP calculation and lock-in rules"
                >ⓘ</button>
              </div>
              <div
                id="stage3-sepp-popover"
                popover="auto"
                class="eb-popover"
                aria-label="IRS Rule 72(t) SEPP calculation and lock-in rules"
              >
                <strong>IRS Rule 72(t) Substantially Equal Periodic Payments (SEPP)</strong>
                <ul style="margin:0.4rem 0 0;padding-inline-start:1.1rem;display:grid;gap:0.25rem;">
                  <li><strong>IRS Notice 2022-6 methods:</strong> Compares annual RMD recalculation against Fixed Amortization and Fixed Annuitization using an interest ceiling up to <code>max(5.0%, 120% of federal mid-term rate)</code>.</li>
                  <li><strong>Per-owner IRA split:</strong> Rule 72(t) applies per IRA owner and account. Custodians allow splitting an IRA before starting so the SEPP IRA holds only the <code>IRA Split for Spending Target</code> balance while the remainder stays unencumbered.</li>
                  <li><strong>Lock-in &amp; recapture:</strong> Fixed payments must continue unmodified for the longer of <strong>5 full years</strong> or until <strong>age 59½</strong>; early changes or extra draws trigger retroactive 10% IRC §72(t)(4) penalties plus interest on all prior SEPP payouts.</li>
                </ul>
              </div>
              <label class="checkbox-row" for="stage3-enable-sepp-toggle" style="margin-top:0.35rem;">
                <input type="checkbox" id="stage3-enable-sepp-toggle" data-action="toggle-stage3-sepp" ${
                  profile.enable_sepp ? "checked" : ""
                }>
                <span>Include Rule 72(t) fixed IRA withdrawals in my retirement plan</span>
              </label>
            </div>
            <div class="chart-controls-inline stage-calc-toolbar">
              <label for="stage3-sepp-rate-select">Interest rate:</label>
              <select id="stage3-sepp-rate-select" data-action="change-stage3-sepp-rate">
                <option value="2pct" ${S.STAGE3_SEPP_RATE === "2pct" ? "selected" : ""}>2.0%</option>
                <option value="3pct" ${S.STAGE3_SEPP_RATE === "3pct" ? "selected" : ""}>3.0%</option>
                <option value="4pct" ${S.STAGE3_SEPP_RATE === "4pct" ? "selected" : ""}>4.0%</option>
                <option value="5pct" ${
                  S.STAGE3_SEPP_RATE === "5pct" ? "selected" : ""
                }>5.0% (IRS safe harbor max)</option>
              </select>
              <label for="stage3-sepp-table-select">IRS life table:</label>
              <select id="stage3-sepp-table-select" data-action="change-stage3-sepp-table">
                <option value="single_life" ${
                  S.STAGE3_SEPP_TABLE === "single_life" ? "selected" : ""
                }>Single Life (Table I)</option>
                <option value="uniform_lifetime" ${
                  S.STAGE3_SEPP_TABLE === "uniform_lifetime" ? "selected" : ""
                }>Uniform Lifetime (Table III)</option>
              </select>
            </div>
          </div>
          <div tabindex="0" role="region" aria-label="IRS Rule 72(t) payout matrix" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>IRS Notice 2022-6 Method</th>
                  <th class="num-col">Annual Payout</th>
                  <th class="num-col">Monthly Payout</th>
                  <th class="num-col">IRA Split for Spending Target</th>
                </tr>
              </thead>
              <tbody>${seppMethodsHtml}</tbody>
            </table>
          </div>
        </div>
      </details>
    `;
  }

  function renderTaxAndSeppActionsCardHtml(lc, state) {
    const det = lc?.stage_detection || {};
    const activeStage = Number(det.active_stage || 1);
    const tracker = lc?.ytd_tax_action_tracker;
    const trackerVisible = Boolean(tracker && tracker.visible);
    const yr = Number(tracker?.year || Number(WC.fmt.todayIsoLocal().slice(0, 4)));

    if (activeStage === 3) {
      const ytdHtml = trackerVisible
        ? renderYtdTaxActionTrackerHtml(lc, { isTopOfCard: true })
        : "";
      const seppHtml = renderStage3SeppAccordionHtml(lc?.active_stage_telemetry || {}, state);
      const cardTitle = trackerVisible
        ? `Current-Year Tax & Rule 72(t) Actions (${yr})`
        : "IRS Rule 72(t) Early Access Calculator";
      return renderWidgetCard({
        widgetId: "tax_and_sepp_actions",
        title: cardTitle,
        isWide: true,
        bodyHtml: `${ytdHtml}${seppHtml}`,
      });
    }

    if (!trackerVisible) {
      return "";
    }

    return renderWidgetCard({
      widgetId: "tax_and_sepp_actions",
      title: `Current-Year Tax & Distribution Progress (${yr})`,
      isWide: true,
      bodyHtml: renderYtdTaxActionTrackerHtml(lc, { isTopOfCard: true }),
    });
  }

  function renderLifecycleStageSection(lc, state) {
    const det = lc.stage_detection || {};
    const activeStage = Number(det.active_stage || 1);
    const autoStage = Number(det.auto_detected_stage || 1);
    const stageCatalog = lc.stage_catalog || [];
    const autoMeta = stageCatalog.find((c) => Number(c.stage) === autoStage) || det;
    const s = lc.active_stage_telemetry || {};
    const retProvenance =
      lc.retirement_provenance ||
      lc.accumulation_calculators?.swr_readiness_matrix ||
      s.early_retirement_swr_matrix ||
      {};
    const owners = getOwnerLabels();
    const profile = state?.user_profile || {};

    const activeStageBadgeHtml = `<span class="freshness-badge">${escapeHtml(
      det.name || "Accumulation"
    )}${det.is_overridden ? " · Preview" : ""}</span>`;

    const transitionNotice = det.transition_notice
      ? `
      <div class="stage-transition-notice" role="status">
        <div class="stage-transition-notice-content">
          <span class="stage-transition-notice-icon" aria-hidden="true">ℹ</span>
          <div class="stage-transition-notice-body">
            <div>
              <strong>Your plan transitioned from ${escapeHtml(
                det.transition_notice.prior_stage_name
              )} to ${escapeHtml(det.transition_notice.new_stage_name)} (${escapeHtml(
          det.transition_notice.reason
        )}).</strong>
            </div>
            <div class="stage-transition-notice-sub">
              You can preview ${escapeHtml(
                det.transition_notice.prior_stage_name
              )} or any other stage anytime under Projections life stage in Settings.
            </div>
          </div>
        </div>
        <div class="stage-transition-notice-actions">
          <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Stage settings</button>
          <button type="button" class="btn btn-sm btn-primary" data-dismiss-transition-notice="${
            det.transition_notice.new_stage
          }">Got it</button>
        </div>
      </div>`
      : "";

    const previewBanner = det.is_overridden
      ? `
      <div class="stage-preview-banner" role="status">
        <span><strong>Previewing: ${escapeHtml(det.name)}</strong> — your profile currently matches <strong>${escapeHtml(
          autoMeta.name || "Accumulation"
        )}</strong>.</span>
        <div class="button-row">
          <button type="button" class="btn btn-sm" id="btn-reset-stage-override" data-reset-stage-override="true">Reset to auto-detected stage</button>
          <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Stage settings</button>
        </div>
      </div>`
      : "";

    const householdLabel = owners.hasPartner ? `${owners.p1} & ${owners.p2}` : owners.p1;
    const breakevenR0 =
      activeStage >= 2 ? renderBreakevenR0InlineHtml(s, retProvenance) : null;
    let headlineMetric = "";
    let stageSpecificPopoverHtml = "";
    if (activeStage === 1) {
      const targetFiNum = Number(s.target_fi_number || 0);
      if (targetFiNum <= 0) {
        headlineMetric = `Savings: <strong>${fmtPct(
          s.savings_rate_pct,
          1
        )}</strong> (${fmtCurrency(s.annual_savings_dollars)}/yr) · FI: <strong>—</strong>`;
      } else {
        const stage1YearsText =
          s.already_fi || s.years_to_fi === 0
            ? "Reached"
            : s.years_to_fi !== null && s.years_to_fi !== undefined
            ? `${formatYearsReadout(s.years_to_fi)} yrs`
            : "45+ yrs";
        headlineMetric = `Savings: <strong>${fmtPct(
          s.savings_rate_pct,
          1
        )}</strong> (${fmtCurrency(s.annual_savings_dollars)}/yr) · FI: <strong>${fmtCurrency(
          s.target_fi_number
        )}</strong> (${fmtPct(s.fi_progress_pct, 1)}, ${escapeHtml(stage1YearsText)})`;
      }
    } else if (activeStage === 2) {
      headlineMetric = `Reserve: <strong>${fmtCurrency(
        s.defensive_tent_dollars
      )}</strong> (${formatYearsReadout(
        s.defensive_runway_years
      )} yrs) <button type="button" class="info-popover-btn" id="btn-stage2-reserve-bridge-info" popovertarget="stage2-reserve-bridge-popover" aria-label="Cash and bond reserve vs pre-59½ taxable bridge runway">ⓘ</button> · ${
        breakevenR0.inlineHtml
      }`;
      stageSpecificPopoverHtml = `
        <div
          id="stage2-reserve-bridge-popover"
          popover="auto"
          class="eb-popover"
          aria-label="Cash and bond reserve vs pre-59½ taxable bridge runway"
        >
          <strong>Cash &amp; Bond Reserve vs. Taxable Bridge Runway</strong>
          <p style="margin:0.35rem 0 0;">
            <strong>Cash &amp; Bond Reserve (${fmtCurrency(
              s.defensive_tent_dollars
            )} · ${formatYearsReadout(
        s.defensive_runway_years
      )} yrs):</strong> Total cash and bond holdings across all accounts—including IRAs, Roth, HSA, and 401(k)s—that cushion early retirement against stock market drops via tax-sheltered rebalancing.
          </p>
          <p style="margin:0.35rem 0 0;">
            <strong>Taxable Bridge Runway (${formatYearsReadout(
              s.taxable_bridge_runway_years ?? 0
            )} yrs):</strong> Penalty-free cash and taxable brokerage balances accessible before age 59½ without tapping retirement accounts or starting a Rule 72(t) schedule.
          </p>
        </div>`;
    } else if (activeStage === 3) {
      const rw = s.bellman_roth_conversion_window || {};
      headlineMetric = `Withdrawal rate: <strong>${fmtPct(
        s.live_swr_pct,
        1
      )}</strong> · ACA credit: <strong>${fmtCurrency(
        s.aca_estimated_annual_subsidy
      )}/yr</strong> <button type="button" class="info-popover-btn" id="btn-stage3-aca-sepp-info" popovertarget="stage3-aca-sepp-popover" aria-label="2026 ACA 400% FPL cliff and Rule 72(t) SEPP details">ⓘ</button> · Conv. room: <strong>${fmtCurrency(
        rw.recommended_annual_conversion
      )}/yr</strong> · ${breakevenR0.inlineHtml}`;
      stageSpecificPopoverHtml = `
        <div
          id="stage3-aca-sepp-popover"
          popover="auto"
          class="eb-popover"
          aria-label="2026 ACA 400% FPL cliff and Rule 72(t) SEPP details"
        >
          <strong>2026 ACA 400% FPL Cliff &amp; Rule 72(t) SEPP</strong>
          <p style="margin:0.35rem 0 0;">
            <strong>2026 ACA 400% FPL Cliff (${fmtCurrency(
              s.aca_400_fpl_cliff_magi
            )} MAGI):</strong> Once enhanced health credits expire in 2026, exceeding 400% of the Federal Poverty Level by $1 forfeits 100% of ACA premium tax credits (including 100% of Social Security in ACA MAGI).
          </p>
          <p style="margin:0.35rem 0 0;">
            <strong>Rule 72(t) SEPP Lock-In &amp; IRA Split:</strong> Substantially Equal Periodic Payments waive the 10% pre-59½ penalty on personal IRAs, but lock fixed annual withdrawals for the longer of 5 years or until age 59½. You can split off a dedicated SEPP IRA sized to your exact spending gap rather than locking your entire Traditional IRA.
          </p>
        </div>`;
    } else if (activeStage === 4) {
      const cliff = s.next_irmaa_cliff || {};
      headlineMetric = `IRMAA: <strong>Tier ${
        s.current_irmaa_tier
      }</strong> (${fmtCurrency(
        cliff.headroom_dollars
      )} headroom) <button type="button" class="info-popover-btn" id="btn-stage-irmaa-roth-info" popovertarget="stage-irmaa-roth-popover" aria-label="Medicare IRMAA 2-year lookback and inherited Roth 10-year window">ⓘ</button> · Pre-RMD: <strong>${
        s.pre_rmd_conversion_runway_years
      } yrs</strong> · ${breakevenR0.inlineHtml}`;
      stageSpecificPopoverHtml = `
        <div
          id="stage-irmaa-roth-popover"
          popover="auto"
          class="eb-popover"
          aria-label="Medicare IRMAA 2-year lookback and inherited Roth 10-year window"
        >
          <strong>IRMAA 2-Year Lookback Cliff &amp; Inherited Roth Window</strong>
          <p style="margin:0.35rem 0 0;">
            <strong>IRMAA 2-Year Lookback Cliff:</strong> Medicare Part B and Part D surcharges use your Form 1040 MAGI from 2 years earlier (for example, age-63 Roth conversions affect age-65 Medicare premiums). Crossing a tier threshold by $1 triggers the full annual surcharge per Medicare enrollee.
          </p>
          <p style="margin:0.35rem 0 0;">
            <strong>Inherited Roth 10-Year Tax-Free Window:</strong> Non-spouse heirs can hold an inherited Roth IRA for up to 10 years after death with zero annual required withdrawals and 100% tax-free compounding before withdrawing in year 10.
          </p>
        </div>`;
    } else {
      const cliff = s.irmaa_bracket_distance || {};
      headlineMetric = `RMD: <strong>${fmtCurrency(
        s.required_rmd_dollars
      )}</strong> · IRMAA headroom: <strong>${fmtCurrency(
        cliff.headroom_dollars
      )}</strong> · Roth 10-yr factor: <strong>${Number(
        s.roth_10yr_inheritance_multiplier || 0
      ).toFixed(
        1
      )}×</strong> <button type="button" class="info-popover-btn" id="btn-stage-irmaa-roth-info" popovertarget="stage-irmaa-roth-popover" aria-label="Medicare IRMAA 2-year lookback and inherited Roth 10-year window">ⓘ</button> · ${
        breakevenR0.inlineHtml
      }`;
      stageSpecificPopoverHtml = `
        <div
          id="stage-irmaa-roth-popover"
          popover="auto"
          class="eb-popover"
          aria-label="Medicare IRMAA 2-year lookback and inherited Roth 10-year window"
        >
          <strong>IRMAA 2-Year Lookback Cliff &amp; Inherited Roth Window</strong>
          <p style="margin:0.35rem 0 0;">
            <strong>IRMAA 2-Year Lookback Cliff:</strong> Medicare Part B and Part D surcharges use your Form 1040 MAGI from 2 years earlier; crossing a tier threshold by $1 adds the full annual surcharge per Medicare enrollee.
          </p>
          <p style="margin:0.35rem 0 0;">
            <strong>Inherited Roth 10-Year Tax-Free Window:</strong> Non-spouse heirs can hold an inherited Roth IRA for up to 10 years after death with zero annual required withdrawals and 100% tax-free compounding before withdrawing in year 10.
          </p>
        </div>`;
    }

    const liabSum =
      lc.liability_summary || state?.widgets?.decumulation_tax_projection?.liability_summary || {};
    let debtFreeInlineHtml = "";
    let debtFreePopoverHtml = "";
    if (liabSum.has_liabilities && Number(liabSum.liability_bal || 0) < -0.5) {
      const absDebt = Math.abs(Number(liabSum.liability_bal || 0));
      if (liabSum.has_unscheduled_debt) {
        debtFreeInlineHtml = ` · Debt: <strong class="text-red">-${fmtCurrency(
          absDebt
        )}</strong> (unlinked loan) <button type="button" class="info-popover-btn" id="btn-stage-debt-free-info" popovertarget="stage-debt-free-popover" aria-label="Projected debt payoff details">ⓘ</button>`;
      } else if (
        liabSum.debt_free_years !== null &&
        liabSum.debt_free_years !== undefined &&
        liabSum.debt_free_calendar_year
      ) {
        debtFreeInlineHtml = ` · Debt-Free: <strong>${formatYearsReadout(
          liabSum.debt_free_years
        )} yrs (${
          liabSum.debt_free_calendar_year
        })</strong> <button type="button" class="info-popover-btn" id="btn-stage-debt-free-info" popovertarget="stage-debt-free-popover" aria-label="Projected debt payoff details">ⓘ</button>`;
      } else {
        debtFreeInlineHtml = ` · Debt: <strong class="text-red">-${fmtCurrency(
          absDebt
        )}</strong> (45+ yrs) <button type="button" class="info-popover-btn" id="btn-stage-debt-free-info" popovertarget="stage-debt-free-popover" aria-label="Projected debt payoff details">ⓘ</button>`;
      }

      const perAcctRows = (liabSum.per_account_payoff || [])
        .map((p) => {
          const isLoan = String(p.account_type || "").toLowerCase() === "loan";
          const aprText = Number(p.apr_pct || 0) > 0 ? `${fmtPct(p.apr_pct, 2)} APR` : "0% APR";
          const sourceText = p.is_unscheduled
            ? "Unlinked transfers"
            : p.payment_below_interest
            ? "Payment ≤ monthly interest"
            : isLoan
            ? `${fmtCurrency(p.monthly_payment_nominal)}/mo transfer`
            : "Monthly surplus paydown (highest APR first)";
          const payoffText = p.payoff_calendar_year
            ? `Paid off ${p.payoff_calendar_year} (${Number(p.payoff_years || 0).toFixed(1)} yrs)`
            : p.is_unscheduled
            ? "Link transfers to project"
            : "45+ yrs";
          return `
            <div class="app-freshness-row">
              <span>${escapeHtml(p.name)} <span class="field-hint">(${aprText} · ${escapeHtml(
            sourceText
          )})</span></span>
              <span><strong>-${fmtCurrency(Math.abs(Number(p.initial_balance || 0)))}</strong> · ${escapeHtml(
            payoffText
          )}</span>
            </div>`;
        })
        .join("");
      const firstUnlinked = (liabSum.per_account_payoff || []).find((p) => p.is_unscheduled);
      const unlinkedActionHtml = firstUnlinked
        ? `<div class="button-row" style="margin-top:0.5rem;">
            <button type="button" class="btn btn-sm" data-goto-unlinked-loan="${firstUnlinked.account_id}">Link loan transfers in Accounts →</button>
          </div>`
        : "";

      debtFreePopoverHtml = `
        <div
          id="stage-debt-free-popover"
          popover="auto"
          class="eb-popover"
          aria-label="Projected debt payoff breakdown"
        >
          <strong>Projected Debt Payoff</strong>
          <p style="margin:0.35rem 0 0;">
            Loan accounts amortize from trailing 12-month Checking → Loan transfers, and revolving credit card balances absorb working monthly cash surplus in highest-APR-first order before new brokerage additions.
          </p>
          <div class="app-freshness-list">${perAcctRows}</div>
          ${unlinkedActionHtml}
        </div>`;
    }

    const cfStrip = state?.widgets?.cash_flow_run_rate || {};
    const cfSource = String(cfStrip.cash_flow_source || "register_12m");
    const regMos = Number(cfStrip.register_history_months ?? 0);
    const threshMos = Number(cfStrip.bootstrap_threshold_months ?? 12);
    let cfProvenanceInlineHtml = "";
    if (cfSource === "starting_estimates") {
      cfProvenanceInlineHtml = ` · <span class="badge-amber" data-cashflow-provenance="starting_estimates">Starting estimates (${regMos.toFixed(
        1
      )} of ${threshMos} mos in register)</span> <button type="button" class="btn-link" data-goto-starting-estimates="true">Edit estimates</button>`;
    } else if (cfSource === "register_annualized") {
      cfProvenanceInlineHtml = ` · <span class="badge-amber" data-cashflow-provenance="register_annualized">Annualized from ${regMos.toFixed(
        1
      )} mos of register entries</span>`;
    }

    const headlineStripHtml = `
      <div class="stage-headline-strip" id="stage-headline-strip">
        <div class="stage-headline-text">
          <strong>${escapeHtml(det.name || "Accumulation")}</strong> (${escapeHtml(
      householdLabel
    )}) · ${headlineMetric}${debtFreeInlineHtml}${cfProvenanceInlineHtml}
        </div>
        <button type="button" class="btn btn-sm stage-headline-btn" data-goto-profile-settings="true">Profile &amp; stage settings</button>
        ${stageSpecificPopoverHtml}
        ${breakevenR0 ? breakevenR0.popoverHtml : ""}
        ${debtFreePopoverHtml}
      </div>
    `;

    let stageBody = "";
    if (activeStage === 1) {
      stageBody = renderAccumulationCalculatorsBlock(lc.accumulation_calculators, 1, state);
    } else if (activeStage === 2) {
      const rows = (s.retirement_date_stress_tests || [])
        .map(
          (r) => `
          <tr>
            <th scope="row">${escapeHtml(r.scenario)}</th>
            <td class="num-col">${fmtCurrency(r.starting_wealth)}</td>
            <td class="num-col">${fmtPct(r.implied_swr_pct, 1)}</td>
          </tr>
        `
        )
        .join("");
      stageBody = `
        <div class="sub-card-section">
          <div class="sub-card-head">
            <h3>Retirement Date &amp; Sequence Stress Checks</h3>
            <span class="field-hint">Taxable bridge runway: <strong>${formatYearsReadout(
              s.taxable_bridge_runway_years
            )} yrs</strong></span>
          </div>
          <div tabindex="0" role="region" aria-label="Retirement date stress tests" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Market scenario</th>
                  <th class="num-col">Starting portfolio</th>
                  <th class="num-col">Initial withdrawal rate</th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>
        ${renderAccumulationCalculatorsBlock(lc.accumulation_calculators, 2, state)}
      `;
    } else if (activeStage === 3) {
      const rw = s.bellman_roth_conversion_window || {};
      const erSwr = s.early_retirement_swr_matrix || {};
      const activeErSwrPolicy = resolveActiveSwrMatrixPolicy(erSwr, state);
      const activeErSwrRows =
        activeErSwrPolicy === "dynamic"
          ? erSwr.dynamic_rows || erSwr.rows || []
          : erSwr.fixed_rows || erSwr.rows || [];
      const erDurs = erSwr.durations || [];
      const erDurHeaders = erDurs.map((d) => `<th class="num-col">${d} yrs</th>`).join("");
      const erSwrRowsHtml = activeErSwrRows
        .map((r) => {
          const cells = erDurs
            .map((d) => {
              const p = r.survival_by_duration && r.survival_by_duration[String(d)];
              const cls = p >= 90 ? "text-green" : p >= 75 ? "text-amber" : "text-red";
              return `<td class="num-col ${cls}">${p !== undefined ? fmtPct(p, 1) : "—"}</td>`;
            })
            .join("");
          return `
            <tr>
              <th scope="row">${fmtPct(r.swr_pct, 1)}</th>
              <td class="num-col">${fmtCurrency(r.annual_spending_supported)}/yr</td>
              ${cells}
            </tr>
          `;
        })
        .join("");

      const isNomStage3 = isNominalDollarsMode(state);
      const hasStage3GuaranteedIncome =
        Math.max(0, Number(profile.ss_annual_fra || 0)) +
          (owners.hasPartner ? Math.max(0, Number(profile.spouse_ss_annual_fra || 0)) : 0) +
          Math.max(0, Number(profile.pension_annual || 0)) +
          (owners.hasPartner ? Math.max(0, Number(profile.spouse_pension_annual || 0)) : 0) +
          Math.max(0, Number(s.scheduled_peak_inflow_annual || 0)) >
        0;
      const unfundedStage3Msg = hasStage3GuaranteedIncome
        ? "$0 liquid investment portfolio — this matrix tests withdrawal rates on invested accounts; your guaranteed Social Security or pension income is modeled in the full-lifetime plan below"
        : "No funded accounts yet — add account balances on Accounts or load demo data";

      stageBody = `
        <div class="sub-card-section stage-calc-section" data-stage-calculator="stage3-swr-matrix">
          <div class="sub-card-head">
            <div>
              <h3>Early-Retirement Safe Withdrawal Rate Matrix${
                isNomStage3 ? " (Today's Real $)" : ""
              }</h3>
              <p class="field-hint" data-provenance="stage3-swr">${
                erSwr.is_unfunded
                  ? `${unfundedStage3Msg} · Assumed ${formatSwrProvenanceInline(
                      erSwr,
                      activeErSwrPolicy
                    )}`
                  : `Survival probability on ${fmtCurrency(erSwr.basis_wealth)} portfolio${
                      isNomStage3 ? " (Today's Real $)" : ""
                    } · Assumed ${formatSwrProvenanceInline(
                      erSwr,
                      activeErSwrPolicy
                    )} · 400% FPL cliff: <strong>${fmtCurrency(
                      s.aca_400_fpl_cliff_magi
                    )}</strong> · ${escapeHtml(rw.limiting_corridor_reason || "")}`
              }</p>
            </div>
            <div class="chart-controls-inline stage-calc-toolbar">
              ${renderSwrMatrixPolicyToggleHtml(activeErSwrPolicy)}
            </div>
          </div>
          <div tabindex="0" role="region" aria-label="Early retirement safe withdrawal rate matrix" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Withdrawal rate</th>
                  <th class="num-col">Spending supported</th>
                  ${erDurHeaders}
                </tr>
              </thead>
              <tbody>${erSwrRowsHtml}</tbody>
            </table>
          </div>
        </div>
      `;
    } else if (activeStage === 4) {
      const ssMat = s.ss_claim_matrix || {};
      const isNom = isNominalDollarsMode(state);
      const ssModeKey = isNom ? "nominal" : "real";
      const ssRows = ssMat.by_mode?.[ssModeKey] || [];
      const ssColaPct = Number(ssMat.nominal_cola_pct);
      const ssModeLabel = isNom
        ? `Future Nominal $ at ${ssColaPct.toFixed(1)}%/yr COLA`
        : "Today's Real $";
      const ssRowsHtml = ssRows
        .map(
          (r) => `
          <tr class="${r.is_configured ? "is-active-row" : ""}">
            <th scope="row">Age ${r.claim_age}${
            r.is_configured ? ' <span class="badge-green">Selected</span>' : ""
          }${r.is_fra ? ' <span class="badge-muted">Full Age</span>' : ""}</th>
            <td class="num-col">${fmtPct(r.pct_of_fra, 1)}</td>
            <td class="num-col"><strong>${fmtCurrency(r.starting_annual_benefit)}/yr</strong></td>
            <td class="num-col">${fmtCurrency(r.monthly_benefit)}/mo</td>
            <td class="num-col">${fmtCurrency(r.benefit_at_75_with_cola)}/yr</td>
            <td class="num-col">${fmtCurrency(r.cumulative_gross_by_85)}</td>
            <td class="num-col">${fmtPct(r.taxable_ss_pct, 1)}</td>
            <td class="num-col text-red">-${fmtCurrency(r.estimated_annual_tax)}/yr</td>
            <td class="num-col text-green"><strong>${fmtCurrency(r.net_after_tax_annual)}/yr</strong></td>
          </tr>
        `
        )
        .join("");

      if (ssMat.is_unconfigured) {
        const uncfgMsg =
          ssMat.unconfigured_message ||
          "Enter your estimated Social Security at age 67 in Settings to model claiming ages";
        stageBody = `
          <div class="sub-card-section stage-calc-section" data-stage-calculator="stage4-ss-claiming">
            <div class="sub-card-head">
              <div>
                <h3>Social Security Claiming Age Table (Ages 62–70)</h3>
                <p class="field-hint">Modeled pre-RMD conversion: <strong>${fmtCurrency(
                  s.recommended_pre_rmd_conversion
                )}/yr</strong></p>
              </div>
              <div class="chart-controls-inline stage-calc-toolbar">
                <button type="button" class="btn btn-sm" data-action="open-ss-claiming-sweep">Open 62–70 Sweep ↓</button>
              </div>
            </div>
            <div class="unfunded-empty-banner" role="status">
              <span>${escapeHtml(uncfgMsg)}</span>
              <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Enter Social Security in Settings →</button>
            </div>
          </div>
        `;
      } else {
        const ssModeSummary = ssMat.summary_by_mode?.[ssModeKey] || {};
        const evalFraDisplay = ssModeSummary.eval_fra_annual ?? 0;
        const otherIncomeDisplay = ssModeSummary.other_income_assumed ?? 0;
        const cfgCombinedDisplay = ssModeSummary.combined_annual_at_configured_ages ?? 0;
        const age70MaxDisplay = ssModeSummary.age_70_max_drc_annual ?? 0;
        const ssPopoverBtnHtml = `<button
                  type="button"
                  class="info-popover-btn"
                  id="btn-stage4-ss-info"
                  popovertarget="stage4-ss-claiming-popover"
                  aria-label="How Social Security claiming and taxation are modeled"
                >ⓘ</button>`;
        const ssPopoverBodyHtml = `
            <div
              id="stage4-ss-claiming-popover"
              popover="auto"
              class="eb-popover"
              aria-label="How Social Security claiming and taxation are modeled"
            >
              <strong>How Social Security Claiming &amp; Taxation Are Modeled</strong>
              <ul style="margin:0.4rem 0 0;padding-inline-start:1.1rem;display:grid;gap:0.25rem;">
                <li><strong>IRC §86 provisional income:</strong> Combines non-SS AGI, tax-exempt interest, and <code>50%</code> of gross Social Security—taxing up to <code>50%</code> of benefits above $25,000 Single / $32,000 MFJ and up to <code>85%</code> above $34,000 Single / $44,000 MFJ (<code>85%</code> from $0 under Married Filing Separately).</li>
                <li><strong>Added Tax &amp; Net After-Tax:</strong> <code>Added Tax</code> isolates the marginal federal and state income tax triggered by adding Social Security on top of your other retirement ordinary income and fixed-income interest.</li>
                <li><strong>Joint household sweep:</strong> Sweeps ${escapeHtml(
                  owners.p1
                )}'s claiming age from 62 to 70${
          owners.hasPartner
            ? ` while holding ${escapeHtml(owners.p2)} at their configured claiming age in Settings`
            : ""
        }.</li>
              </ul>
            </div>`;
        stageBody = `
          <div class="sub-card-section stage-calc-section" data-stage-calculator="stage4-ss-claiming">
            <div class="sub-card-head">
              <div>
                <h3>Social Security Claiming Age Table (Ages 62–70) ${ssPopoverBtnHtml}</h3>
                <p class="field-hint">Based on ${fmtCurrency(
                  evalFraDisplay
                )}/yr full-retirement benefit with ${fmtCurrency(
          otherIncomeDisplay
        )}/yr other taxable income (${escapeHtml(
          ssModeLabel
        )}) · Configured benefit: <strong>${fmtCurrency(
          cfgCombinedDisplay
        )}/yr</strong> · Delaying 67→70 max: <strong>${fmtCurrency(
          age70MaxDisplay
        )}/yr</strong> · Modeled pre-RMD conversion${
          isNom ? " (Today's Real $)" : ""
        }: <strong>${fmtCurrency(s.recommended_pre_rmd_conversion)}/yr</strong></p>
              </div>
              <div class="chart-controls-inline stage-calc-toolbar">
                <button type="button" class="btn btn-sm" data-action="open-ss-claiming-sweep">Open 62–70 Sweep ↓</button>
              </div>
            </div>
            <div tabindex="0" role="region" aria-label="Social Security claiming age comparison" class="table-wrapper">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Claiming Age</th>
                    <th class="num-col">% of Age-67</th>
                    <th class="num-col">Starting Annual</th>
                    <th class="num-col">Monthly</th>
                    <th class="num-col">At Age 75 (${
                      isNom ? "Future Nominal $" : "Today's Real $"
                    })</th>
                    <th class="num-col">Cumulative to 85</th>
                    <th class="num-col">Taxable SS %</th>
                    <th class="num-col">Added Tax</th>
                    <th class="num-col">Net After-Tax</th>
                  </tr>
                </thead>
                <tbody>${ssRowsHtml}</tbody>
              </table>
            </div>${ssPopoverBodyHtml}
          </div>
        `;
      }
    } else {
      const isNom = isNominalDollarsMode(state);
      const rmdScenarios =
        (isNom ? s.nominal_rmd_schedule_scenarios : s.rmd_schedule_scenarios) ||
        s.rmd_schedule_scenarios ||
        {};
      const rmdSubtitleMode = isNom ? "Future Nominal $" : "Today's Real $";
      const rmdColUnit = isNom ? "Nominal $" : "Today's $";
      const activeRmdMode = S.STAGE5_RMD_SCENARIO === "no_conversions" ? "no_conversions" : "optimal";
      const activeRmdRows = rmdScenarios[activeRmdMode] || rmdScenarios.optimal || [];
      const activeFirstRmd =
        activeRmdRows.length > 0
          ? Number(activeRmdRows[0].required_rmd || 0)
          : Number(
              activeRmdMode === "no_conversions"
                ? s.projected_first_rmd_no_conversions_dollars
                : s.projected_first_rmd_dollars
            );
      const rmdRowsHtml = activeRmdRows
        .map((r) => {
          const agesStr =
            owners.hasPartner && r.spouse_age !== null && r.spouse_age !== undefined
              ? `${r.age} / ${r.spouse_age}`
              : String(r.age);
          return `
            <tr>
              <th scope="row">${r.year}</th>
              <td>${escapeHtml(agesStr)}</td>
              <td class="num-col">${Number(r.irs_factor).toFixed(1)}</td>
              <td class="num-col">${fmtPct(r.rmd_pct, 1)}</td>
              <td class="num-col">${fmtCurrency(r.projected_trad_balance || 0)}</td>
              <td class="num-col"><strong>${fmtCurrency(r.required_rmd || 0)}</strong></td>
              <td class="num-col">${fmtCurrency(r.estimated_total_tax || 0)}</td>
            </tr>
          `;
        })
        .join("");

      const p1BirthYr = Number(profile.birth_year);
      const p2BirthYr = Number(profile.spouse_birth_year);
      const hasSpouseOver10YrDiff = Boolean(
        owners.hasPartner &&
          Number.isFinite(p1BirthYr) &&
          p1BirthYr > 0 &&
          Number.isFinite(p2BirthYr) &&
          p2BirthYr > 0 &&
          Math.abs(p1BirthYr - p2BirthYr) > 10
      );
      const spouseAgeGapYrs = hasSpouseOver10YrDiff ? Math.abs(p1BirthYr - p2BirthYr) : 0;

      stageBody = `
        <div class="sub-card-section stage-calc-section" data-stage-calculator="stage5-rmd-schedule">
          <div class="sub-card-head">
            <div>
              <h3>SECURE 2.0 Required Minimum Distribution Schedule <button
                type="button"
                class="info-popover-btn"
                id="btn-stage5-rmd-table-info"
                popovertarget="stage5-rmd-table-popover"
                aria-label="IRS Uniform Lifetime Table III RMD rules"
              >ⓘ</button></h3>
              <p class="field-hint">IRS Uniform Lifetime Table III schedule starting at age ${
                s.rmd_start_age
              } (${escapeHtml(rmdSubtitleMode)}) · Baseline first RMD: <strong>${fmtCurrency(
        activeFirstRmd
      )}</strong> · Safe spending ceiling${isNom ? " (Today's $)" : ""}: <strong>${fmtCurrency(
        s.safe_spending_ceiling
      )}/yr</strong></p>
              ${
                hasSpouseOver10YrDiff
                  ? `<p class="field-hint"><strong>Spouse age difference (${spouseAgeGapYrs} yrs):</strong> Modeled using IRS Uniform Lifetime Table III; Joint and Last Survivor Table II for a sole-beneficiary spouse more than 10 years younger is not modeled separately.</p>`
                  : ""
              }
            </div>
            <div class="chart-controls-inline stage-calc-toolbar">
              <div class="pill-group" role="group" aria-label="RMD schedule tax plan">
                <button
                  type="button"
                  class="pill-btn ${activeRmdMode === "optimal" ? "is-active" : ""}"
                  data-rmd-tax-mode="optimal"
                  aria-pressed="${activeRmdMode === "optimal" ? "true" : "false"}"
                >Modeled Conversions</button>
                <button
                  type="button"
                  class="pill-btn ${activeRmdMode === "no_conversions" ? "is-active" : ""}"
                  data-rmd-tax-mode="no_conversions"
                  aria-pressed="${activeRmdMode === "no_conversions" ? "true" : "false"}"
                >No-Conversion</button>
              </div>
            </div>
          </div>
          <div tabindex="0" role="region" aria-label="SECURE 2.0 required minimum distribution schedule" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Year</th>
                  <th>${owners.hasPartner ? "Ages (P1 / P2)" : "Age"}</th>
                  <th class="num-col">IRS Table III Factor</th>
                  <th class="num-col">RMD %</th>
                  <th class="num-col">Ending Traditional IRA (${rmdColUnit})</th>
                  <th class="num-col">Required RMD (${rmdColUnit})</th>
                  <th class="num-col">Est. Total Tax (${rmdColUnit})</th>
                </tr>
              </thead>
              <tbody>${
                rmdRowsHtml ||
                '<tr><td colspan="7">No Traditional IRA balance remaining at RMD age.</td></tr>'
              }</tbody>
            </table>
          </div>
          <div
            id="stage5-rmd-table-popover"
            popover="auto"
            class="eb-popover"
            aria-label="IRS Uniform Lifetime Table III RMD rules"
          >
            <strong>SECURE 2.0 &amp; IRS Uniform Lifetime Table III Rules</strong>
            ${
              hasSpouseOver10YrDiff
                ? `<p style="margin:0.35rem 0 0;"><strong>Spouse age difference (${spouseAgeGapYrs} yrs):</strong> Your entered birth years differ by more than 10 years. IRS Joint and Last Survivor Table II (which lowers required minimums when a spouse more than 10 years younger is the sole primary beneficiary) is not modeled separately here.</p>`
                : ""
            }
            <ul style="margin:0.4rem 0 0;padding-inline-start:1.1rem;display:grid;gap:0.25rem;">
              <li><strong>SECURE 2.0 RMD start age:</strong> Age <strong>72</strong> (born ≤1950), <strong>73</strong> (born 1951–1959), or <strong>75</strong> (born ≥1960).</li>
              <li><strong>Formula vs. Ending balance:</strong> Each year's personal RMD equals <code>prior Dec 31 pre-tax Traditional balance ÷ IRS Uniform Lifetime Table III factor</code>; the <code>Ending Traditional IRA</code> column shows projected year-end balance after that year's RMD, conversions, and growth.</li>
              <li><strong>Safe spending ceiling (from portfolio):</strong> Sustainable annual portfolio withdrawal combining after-tax Traditional RMD or withdrawal-rate distributions with Roth and Taxable safe withdrawals (Social Security and pension income are included in the marginal tax calculation on RMDs, not added to this portfolio withdrawal figure). Inherited IRAs are tracked separately in the Beneficiary RMD schedule.</li>
            </ul>
          </div>
        </div>
      `;
    }

    const stageInfoBtnHtml = `
      <button
        type="button"
        class="info-popover-btn"
        id="btn-lifecycle-stage-info"
        popovertarget="lifecycle-stage-popover"
        aria-label="How life stages work on Projections"
      >ⓘ</button>
    `;

    const stageInfoPopoverHtml = `
      <div
        id="lifecycle-stage-popover"
        popover="auto"
        class="eb-popover"
        aria-label="How life stages work on Projections"
      >
        <strong>How Life Stages Work</strong>
        <p style="margin:0.35rem 0 0;">
          <strong>Top card vs. lifetime charts below:</strong> Your active life stage is selected automatically from your retirement status and years to retirement in Settings (or previewed via <strong>Projections life stage</strong> in Settings) without changing the full-lifetime <strong>Projections &amp; Tax Plan</strong> below (which always models every remaining year through age ${escapeHtml(
            String(profile.plan_end_age ?? 95)
          )}).
        </p>
        <ul style="margin:0.45rem 0 0;padding-inline-start:1.1rem;display:grid;gap:0.25rem;">
          <li><strong>Auto-detect from profile:</strong> Selects your active stage (${escapeHtml(
            autoMeta.name || "Accumulation"
          )}) from your ages and retirement status in Settings.</li>
          <li><strong>1. Accumulation</strong> <em>(&gt;5 yrs to retirement)</em>: Savings rate, FI target, Time-to-FI, and savings projection cone.</li>
          <li><strong>2. Pre-Retirement</strong> <em>(≤5 yrs out)</em>: Adds retirement date stress checks, cash/bond reserve runway, and withdrawal readiness matrix.</li>
          <li><strong>3. Early Retirement</strong> <em>(retired pre-Medicare)</em>: ACA health credit headroom, Roth conversion room, early withdrawal matrix, and optional IRS Rule 72(t) calculator.</li>
          <li><strong>4. Medicare</strong> <em>(Medicare window pre-RMD)</em>: Medicare IRMAA lookback headroom, pre-RMD conversion runway, and Social Security claiming ages (62–70).</li>
          <li><strong>5. Required RMDs</strong> <em>(RMD age+)</em>: SECURE 2.0 required IRA/401(k) schedule, IRMAA headroom, and tax-free Roth heir growth.</li>
        </ul>
        <div class="button-row" style="margin-top:0.55rem;">
          <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Change stage in Settings →</button>
          <button type="button" class="btn btn-sm" data-open-guides-track="saving_and_compounding">Saving guides →</button>
          <button type="button" class="btn btn-sm" data-open-guides-track="safe_withdrawals_and_guardrails">Withdrawal guides →</button>
          <button type="button" class="btn btn-sm" data-open-guides-track="taxes_roth_and_healthcare">Tax &amp; healthcare guides →</button>
        </div>
      </div>
    `;

    const solvedPlanStage = lc.solved_retirement_plan || state?.solved_retirement_plan || null;
    const retiredPlanningAnnotationHtml =
      activeStage >= 3 &&
      solvedPlanStage &&
      solvedPlanStage.active &&
      solvedPlanStage.mode === "solve_spend" &&
      solvedPlanStage.effectively_retired
        ? `
        <div class="cashflow-provenance-banner" id="fi-planning-mode-annotation" data-planning-mode="solve_spend" role="status">
          <span><strong>Withdrawal-Rate Spending:</strong> <strong>${fmtCurrency(
            solvedPlanStage.solved_annual_spending
          )}/yr</strong> (${fmtPct(solvedPlanStage.swr_target_pct, 1)} of ${fmtCurrency(
            solvedPlanStage.projected_retirement_wealth_p50
          )} current liquid net worth).</span>
          <button type="button" class="btn btn-sm" data-goto-profile-settings="true">Change mode in Settings</button>
        </div>`
        : "";

    return renderWidgetCard({
      widgetId: "lifecycle_telemetry",
      title: "Life-Stage Plan",
      headerHtml: `${activeStageBadgeHtml}${stageInfoBtnHtml}`,
      isWide: true,
      bodyHtml: `
        ${transitionNotice}
        ${previewBanner}
        ${headlineStripHtml}
        ${retiredPlanningAnnotationHtml}
        ${stageBody}
        ${stageInfoPopoverHtml}
      `,
    });
  }


  P.ORIGIN_TYPE_LABELS = ORIGIN_TYPE_LABELS;
  Object.assign(P, {
    isNominalDollarsMode,
    getActiveDecumulationView,
    renderFiSpendingBreakdownPopoverHtml,
    formatReturnStressInline,
    syncProfileSpendingPolicyDefault,
    resolveActiveSwrMatrixPolicy,
    renderSwrMatrixPolicyToggleHtml,
    formatSwrProvenanceInline,
    formatBadgeProvenanceInline,
    formatYearsReadout,
    renderAccumulationCalculatorsBlock,
    renderBreakevenR0InlineHtml,
    renderYtdTaxActionTrackerHtml,
    renderStage3SeppAccordionHtml,
    renderTaxAndSeppActionsCardHtml,
    renderLifecycleStageSection,
  });
})();
