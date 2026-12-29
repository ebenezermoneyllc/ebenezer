/**
 * Ebenezer Money Projections State, Toolbar Overrides & What-If Drawer (`projections/proj_state_and_whatif.js`)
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

  const S = (P.state = P.state || {
    PROJECTIONS_CHART_SCALE: "log",
    CONE_TAX_MODE: "optimal",
    SPENDING_CHART_MODE: "total",
    SWR_MATRIX_POLICY_OVERRIDE: null,
    LAST_PROFILE_SPENDING_POLICY: null,
    SORR_SHOCK_ID: "none",
    PROJ_OVERRIDES: {
      retirement_return_basis: null,
      optimization_goal: null,
      return_haircut: null,
    },
    LAST_SAVED_PROFILE_SNAPSHOT: {
      slug: null,
      retirement_return_basis: null,
      optimization_goal: null,
      return_haircut: null,
    },
    PREVIEW_FETCH_SEQ: 0,
    STAGE3_SEPP_RATE: "5pct",
    STAGE3_SEPP_TABLE: "single_life",
    STAGE5_RMD_SCENARIO: "optimal",
    SELECTED_BENEFICIARY_ACCOUNT_ID: "all",
    BENEFICIARY_ACCORDION_OPEN: false,
    CAPEX_ACCORDION_OPEN: false,
    LAST_USED_FUNDING_ACCOUNT_ID: "",
    WHAT_IF_DRAWER_OPEN: false,
    WHAT_IF_DRAFT: null,
    WHAT_IF_DIRTY_KEYS: new Set(),
    MOSAIC_RELINK_GUARD: false,
    LISTENERS_BOUND: false,
  });

  const OPTIMIZATION_GOAL_LABELS = {
    heirs: "After-Tax Wealth to Heirs",
    self: "Your Lifetime Portfolio (Ignore Heir Taxes)",
    roth_bequest: "Tax-Free Roth Bequest",
  };

  function getEffectiveProjectionsPayload(fallbackState) {
    return WC.state.projectionsPreviewPayload || fallbackState || WC.state.payload;
  }

  function getSavedProfileDefaults(basePayload) {
    const p = (basePayload || WC.state.payload)?.user_profile || {};
    return {
      retirement_return_basis: String(p.retirement_return_basis || "auto"),
      optimization_goal: String(p.optimization_goal || "heirs"),
      return_haircut: String(p.return_haircut || "0%"),
    };
  }

  function getActiveBackendOverrides(basePayload) {
    const saved = getSavedProfileDefaults(basePayload);
    const active = {};
    for (const key of ["retirement_return_basis", "optimization_goal", "return_haircut"]) {
      const ovr = S.PROJ_OVERRIDES[key];
      if (ovr !== null && ovr !== undefined && String(ovr) !== saved[key]) {
        active[key] = String(ovr);
      }
    }
    return active;
  }

  function hasSaveableOverrides(basePayload) {
    const active = getActiveBackendOverrides(basePayload);
    return Boolean(active.retirement_return_basis || active.optimization_goal);
  }

  function hasAnyToolbarOverride(basePayload) {
    const active = getActiveBackendOverrides(basePayload);
    return Object.keys(active).length > 0 || S.SORR_SHOCK_ID !== "none";
  }

  function fetchProjectionsPreviewPayload(activeOverrides) {
    const qs = new URLSearchParams(activeOverrides).toString();
    return WC.api.request(`/api/dashboard?${qs}`);
  }

  function resetOverrides() {
    P.cancelActiveSsSweepStream?.({ silent: true });
    P.resetSsSweepUiState?.();
    S.PREVIEW_FETCH_SEQ += 1;
    S.PROJ_OVERRIDES = {
      retirement_return_basis: null,
      optimization_goal: null,
      return_haircut: null,
    };
    S.SORR_SHOCK_ID = "none";
    S.WHAT_IF_DRAFT = null;
    S.WHAT_IF_DIRTY_KEYS = new Set();
    WC.state.whatIfResult = null;
    WC.state.whatIfSourceRevision = 0;
    WC.state.projectionsPreviewPayload = null;
  }

  const WHAT_IF_INPUT_KEY_BY_ID = {
    "whatif-planning-mode": "retirement_planning_mode",
    "whatif-annual-spend": "annual_spending",
    "whatif-net-income": "net_take_home_pay",
    "whatif-ret-age": "retirement_age",
    "whatif-spouse-ret-age": "spouse_retirement_age",
    "whatif-swr": "swr_target_pct",
    "whatif-ss-age": "ss_claim_age",
    "whatif-spouse-ss-age": "spouse_ss_claim_age",
    "whatif-plan-end-age": "plan_end_age",
    "whatif-spouse-plan-end-age": "spouse_plan_end_age",
    "whatif-event-amount": "event_amount",
    "whatif-event-year": "event_year",
    "whatif-event-name": "event_name",
  };

  const WHAT_IF_REBASEABLE_KEYS = Object.values(WHAT_IF_INPUT_KEY_BY_ID);

  function markWhatIfFieldDirtyByElement(el) {
    const key = el && el.id ? WHAT_IF_INPUT_KEY_BY_ID[el.id] : null;
    if (key) {
      if (!(S.WHAT_IF_DIRTY_KEYS instanceof Set)) S.WHAT_IF_DIRTY_KEYS = new Set();
      S.WHAT_IF_DIRTY_KEYS.add(key);
    }
  }

  function resolveWhatIfBaselineDefaults(state) {
    const src = state || WC.state.payload || {};
    const prof = src.user_profile || {};
    const cf = src.widgets?.cash_flow_run_rate || {};
    const det = src.widgets?.lifecycle_telemetry?.stage_detection || {};
    const isRetiredPlan = Boolean(det.is_retired_plan);
    const filingStatus = String(prof.filing_status || "married_filing_jointly")
      .trim()
      .toLowerCase();
    const hasPartner = WC.isJointPartnerActive(filingStatus, Boolean(prof.has_partner));
    const currentAge1 = Number(prof.age ?? 48);
    const currentAge2 = Number(prof.spouse_age ?? currentAge1);
    const isP1Retired = Boolean(prof.is_retired);
    const isP2Retired = Boolean(prof.spouse_is_retired);
    const rawPlanMode = String(prof.retirement_planning_mode || "fixed_both")
      .trim()
      .toLowerCase();
    const retirementPlanningMode = isRetiredPlan
      ? rawPlanMode === "solve_spend"
        ? "solve_spend"
        : "fixed_both"
      : ["fixed_both", "solve_age", "solve_spend"].includes(rawPlanMode)
        ? rawPlanMode
        : "fixed_both";
    const retSpendMode = String(prof.retirement_spend_mode || "match_current");
    const baseSpendRaw =
      retSpendMode === "planned_budget"
        ? Number(prof.planned_retirement_spend ?? 0)
        : Math.max(0, Number(cf.permanent_core_annual_spend ?? cf.core_annual_spend ?? 0));
    const solvedPlan =
      src.solved_retirement_plan ||
      src.widgets?.lifecycle_telemetry?.solved_retirement_plan ||
      null;
    const coreSpend =
      retirementPlanningMode === "solve_spend" &&
      solvedPlan?.active &&
      solvedPlan.mode === "solve_spend"
        ? Math.round(Math.max(0, Number(solvedPlan.solved_base_budget ?? baseSpendRaw)))
        : Math.round(Math.max(0, baseSpendRaw));
    const earnedNet = Math.round(
      Math.max(0, Number(cf.inflow_breakdown?.earned_income ?? 0))
    );
    const useSolvedAges =
      !isRetiredPlan &&
      retirementPlanningMode === "solve_age" &&
      Boolean(solvedPlan?.active && solvedPlan.mode === "solve_age");
    const retAge = useSolvedAges
      ? Number(solvedPlan.solved_retirement_age ?? prof.retirement_age ?? 60)
      : Number(prof.retirement_age ?? 60);
    const spouseRetAge = useSolvedAges
      ? Number(solvedPlan.solved_spouse_retirement_age ?? prof.spouse_retirement_age ?? retAge)
      : Number(prof.spouse_retirement_age ?? retAge);
    const swrPct = Number(prof.swr_target_pct ?? 4.0);
    const ssAge = Number(prof.ss_claim_age ?? 67);
    const spouseSsAge = Number(prof.spouse_ss_claim_age ?? 67);
    const planEndAge = Number(prof.plan_end_age ?? 95);
    const spousePlanEndAge = Number(prof.spouse_plan_end_age ?? planEndAge);
    const defaultYear = Number(WC.fmt.todayIsoLocal().slice(0, 4)) + 2;
    return {
      isRetiredPlan,
      hasPartner,
      currentAge1,
      currentAge2,
      isP1Retired,
      isP2Retired,
      retirement_planning_mode: retirementPlanningMode,
      annual_spending: coreSpend,
      net_take_home_pay: earnedNet,
      retirement_age: retAge,
      spouse_retirement_age: spouseRetAge,
      swr_target_pct: swrPct,
      ss_claim_age: ssAge,
      spouse_ss_claim_age: spouseSsAge,
      plan_end_age: planEndAge,
      spouse_plan_end_age: spousePlanEndAge,
      event_amount: "",
      event_year: defaultYear,
      event_name: "",
    };
  }

  function rebaseCleanWhatIfDraftFields(defs) {
    if (!S.WHAT_IF_DRAFT) return;
    const dirty = S.WHAT_IF_DIRTY_KEYS instanceof Set ? S.WHAT_IF_DIRTY_KEYS : new Set();
    S.WHAT_IF_DRAFT.isRetiredPlan = defs.isRetiredPlan;
    S.WHAT_IF_DRAFT.hasPartner = defs.hasPartner;
    S.WHAT_IF_DRAFT.currentAge1 = defs.currentAge1;
    S.WHAT_IF_DRAFT.currentAge2 = defs.currentAge2;
    S.WHAT_IF_DRAFT.isP1Retired = defs.isP1Retired;
    S.WHAT_IF_DRAFT.isP2Retired = defs.isP2Retired;
    for (const k of WHAT_IF_REBASEABLE_KEYS) {
      if (!dirty.has(k)) {
        S.WHAT_IF_DRAFT[k] = defs[k];
      }
    }
  }

  function getWhatIfDraft(state) {
    const defs = resolveWhatIfBaselineDefaults(state);
    if (
      !S.WHAT_IF_DRAFT ||
      S.WHAT_IF_DRAFT.isRetiredPlan !== defs.isRetiredPlan ||
      S.WHAT_IF_DRAFT.hasPartner !== defs.hasPartner
    ) {
      S.WHAT_IF_DRAFT = { ...defs };
      S.WHAT_IF_DIRTY_KEYS = new Set();
    } else {
      rebaseCleanWhatIfDraftFields(defs);
    }
    return { defs, draft: S.WHAT_IF_DRAFT };
  }

  function syncWhatIfDraftFromDom(state) {
    const { defs, draft } = getWhatIfDraft(state);
    if (!(S.WHAT_IF_DIRTY_KEYS instanceof Set)) S.WHAT_IF_DIRTY_KEYS = new Set();
    for (const [elId, key] of Object.entries(WHAT_IF_INPUT_KEY_BY_ID)) {
      const el = document.getElementById(elId);
      if (!el) continue;
      draft[key] = el.value;
      if (String(el.value ?? "") !== String(defs[key] ?? "")) {
        S.WHAT_IF_DIRTY_KEYS.add(key);
      }
    }
    return draft;
  }

  function buildWhatIfRequestPayload(state) {
    const effState = state || getEffectiveProjectionsPayload(WC.state.payload);
    const { defs, draft } = getWhatIfDraft(effState);
    syncWhatIfDraftFromDom(effState);
    const req = { ...getActiveBackendOverrides(WC.state.payload) };

    const B = WC.bounds;
    const monetaryMax = B.max("monetary_max");
    const [retMin, retMax] = B.range("retirement_age");
    const [swrMin, swrMax] = B.range("swr_target_pct");
    const [ssMin, ssMax] = B.range("ss_claim_age");
    const [endMin, endMax] = B.range("plan_end_age");
    const [evYrMin, evYrMax] = B.range("whatif_event_year");
    const [evAmtMin, evAmtMax] = B.range("whatif_event_amount");
    const evMinAbs = B.min("whatif_event_min_abs");
    const evNameMaxLen = B.maxLen("whatif_event_name_max_len");

    const rawWiMode = String(
      draft.retirement_planning_mode || defs.retirement_planning_mode || "fixed_both"
    )
      .trim()
      .toLowerCase();
    const wiPlanningMode = defs.isRetiredPlan
      ? rawWiMode === "solve_spend"
        ? "solve_spend"
        : "fixed_both"
      : ["fixed_both", "solve_age", "solve_spend"].includes(rawWiMode)
        ? rawWiMode
        : "fixed_both";
    const basePlanningMode = defs.isRetiredPlan
      ? defs.retirement_planning_mode === "solve_spend"
        ? "solve_spend"
        : "fixed_both"
      : String(defs.retirement_planning_mode || "fixed_both");

    if (wiPlanningMode !== basePlanningMode) {
      req.retirement_planning_mode = wiPlanningMode;
    }

    if (wiPlanningMode !== "solve_spend") {
      const spendNum = Number(draft.annual_spending);
      if (!Number.isFinite(spendNum) || spendNum < 0 || spendNum > monetaryMax) {
        throw new Error(
          `Annual spending must be between 0 and $${monetaryMax.toLocaleString("en-US")}.`
        );
      }
      if (
        Math.abs(spendNum - Number(defs.annual_spending)) >= 0.5 ||
        basePlanningMode === "solve_spend"
      ) {
        req.annual_spending = spendNum;
      }
    }

    if (!defs.isRetiredPlan) {

      const incNum = Number(draft.net_take_home_pay);
      if (!Number.isFinite(incNum) || incNum < 0 || incNum > monetaryMax) {
        throw new Error(
          `Net take-home pay must be between 0 and $${monetaryMax.toLocaleString("en-US")}.`
        );
      }
      if (Math.abs(incNum - Number(defs.net_take_home_pay)) >= 0.5) {
        req.net_take_home_pay = incNum;
      }

      if (wiPlanningMode !== "solve_age") {
        if (!defs.isP1Retired) {
          const retAgeNum = Math.round(Number(draft.retirement_age));
          if (!Number.isFinite(retAgeNum) || retAgeNum < retMin || retAgeNum > retMax) {
            throw new Error(`Retirement age must be between ${retMin} and ${retMax}.`);
          }
          if (retAgeNum > defs.currentAge1 && retAgeNum >= Number(defs.plan_end_age)) {
            throw new Error(
              `Planned retirement age (${retAgeNum}) must be less than plan through age (${defs.plan_end_age}).`
            );
          }
          if (retAgeNum !== Number(defs.retirement_age) || basePlanningMode === "solve_age") {
            req.retirement_age = retAgeNum;
          }
        }

        if (defs.hasPartner && !defs.isP2Retired) {
          const spRetNum = Math.round(Number(draft.spouse_retirement_age));
          if (!Number.isFinite(spRetNum) || spRetNum < retMin || spRetNum > retMax) {
            throw new Error(`Second person retirement age must be between ${retMin} and ${retMax}.`);
          }
          if (spRetNum > defs.currentAge2 && spRetNum >= Number(defs.spouse_plan_end_age)) {
            throw new Error(
              `Second person retirement age (${spRetNum}) must be less than second person plan through age (${defs.spouse_plan_end_age}).`
            );
          }
          if (
            spRetNum !== Number(defs.spouse_retirement_age) ||
            basePlanningMode === "solve_age"
          ) {
            req.spouse_retirement_age = spRetNum;
          }
        }
      }
    }
    if (!defs.isRetiredPlan || wiPlanningMode === "solve_spend") {
      const swrNum = Number(draft.swr_target_pct);
      if (!Number.isFinite(swrNum) || swrNum < swrMin || swrNum > swrMax) {
        throw new Error(
          `Target withdrawal rate must be between ${swrMin.toFixed(1)}% and ${swrMax.toFixed(1)}%.`
        );
      }
      if (Math.abs(swrNum - Number(defs.swr_target_pct)) >= 1e-4) {
        req.swr_target_pct = swrNum;
      }
    }
    const dirty = S.WHAT_IF_DIRTY_KEYS instanceof Set ? S.WHAT_IF_DIRTY_KEYS : new Set();
    if (defs.isRetiredPlan || dirty.has("ss_claim_age")) {
      const ss1Num = Math.round(Number(draft.ss_claim_age));
      if (!Number.isFinite(ss1Num) || ss1Num < ssMin || ss1Num > ssMax) {
        throw new Error(`Social Security start age must be between ${ssMin} and ${ssMax}.`);
      }
      if (ss1Num !== Number(defs.ss_claim_age)) {
        req.ss_claim_age = ss1Num;
      }
    }
    if (defs.hasPartner && (defs.isRetiredPlan || dirty.has("spouse_ss_claim_age"))) {
      const ss2Num = Math.round(Number(draft.spouse_ss_claim_age));
      if (!Number.isFinite(ss2Num) || ss2Num < ssMin || ss2Num > ssMax) {
        throw new Error(
          `Second person Social Security start age must be between ${ssMin} and ${ssMax}.`
        );
      }
      if (ss2Num !== Number(defs.spouse_ss_claim_age)) {
        req.spouse_ss_claim_age = ss2Num;
      }
    }
    if (defs.isRetiredPlan) {

      const endAgeNum = Math.round(Number(draft.plan_end_age));
      if (!Number.isFinite(endAgeNum) || endAgeNum < endMin || endAgeNum > endMax) {
        throw new Error(`Plan through age must be between ${endMin} and ${endMax}.`);
      }
      if (endAgeNum <= defs.currentAge1) {
        throw new Error(
          `Plan through age (${endAgeNum}) must be greater than current age (${defs.currentAge1}).`
        );
      }
      if (endAgeNum !== Number(defs.plan_end_age)) {
        req.plan_end_age = endAgeNum;
      }
      if (defs.hasPartner) {
        const spEndAgeNum = Math.round(Number(draft.spouse_plan_end_age));
        if (!Number.isFinite(spEndAgeNum) || spEndAgeNum < endMin || spEndAgeNum > endMax) {
          throw new Error(`Second person plan through age must be between ${endMin} and ${endMax}.`);
        }
        if (spEndAgeNum <= defs.currentAge2) {
          throw new Error(
            `Second person plan through age (${spEndAgeNum}) must be greater than second person current age (${defs.currentAge2}).`
          );
        }
        if (spEndAgeNum !== Number(defs.spouse_plan_end_age)) {
          req.spouse_plan_end_age = spEndAgeNum;
        }
      }

      const evAmtRaw = String(draft.event_amount ?? "").trim();
      if (evAmtRaw !== "" && Number(evAmtRaw) !== 0) {
        const evAmt = Number(evAmtRaw);
        const evYr = Math.round(Number(draft.event_year));
        if (
          !Number.isFinite(evAmt) ||
          evAmt < evAmtMin ||
          evAmt > evAmtMax ||
          Math.abs(evAmt) < evMinAbs
        ) {
          throw new Error("Enter a valid dollar amount for the one-time windfall or outlay.");
        }
        if (!Number.isFinite(evYr) || evYr < evYrMin || evYr > evYrMax) {
          throw new Error(`Enter a valid calendar year between ${evYrMin} and ${evYrMax}.`);
        }
        const rawEvName = String(draft.event_name || "").trim();
        if (rawEvName.length > evNameMaxLen) {
          throw new Error(`Event label must be at most ${evNameMaxLen} characters.`);
        }
        const evName =
          rawEvName || (evAmt > 0 ? "One-Time Windfall" : "One-Time Outlay");
        req.one_time_event = {
          year: evYr,
          amount: evAmt,
          name: evName,
        };
      }
    }
    return req;
  }

  function renderWhatIfDrawerHtml(state) {
    const inStaticDemo = Boolean(WC.isStaticDemo?.());
    const { defs, draft } = getWhatIfDraft(state);
    const owners = getOwnerLabels();
    const wiRes = WC.state.whatIfResult;
    const hasResult = Boolean(wiRes && wiRes.what_if && wiRes.baseline);
    const isNom = P.isNominalDollarsMode(state);
    const modeKey = isNom ? "nominal" : "real";
    const staticDemoNoteHtml = inStaticDemo
      ? `<div class="cashflow-provenance-banner" id="what-if-static-demo-note" role="status"><strong>Static browser demo:</strong> <strong>Planning mode</strong> previews run in the browser demo, while custom age, spending, income, and windfall numbers compute live in the local Ebenezer Money app.</div>`
      : "";

    let leversHtml = "";
    if (!defs.isRetiredPlan) {
      const rawDraftMode = String(
        draft.retirement_planning_mode || defs.retirement_planning_mode || "fixed_both"
      )
        .trim()
        .toLowerCase();
      const activeWiMode = ["fixed_both", "solve_age", "solve_spend"].includes(rawDraftMode)
        ? rawDraftMode
        : "fixed_both";
      const spendInactive = activeWiMode === "solve_spend";
      const spendDisabled = spendInactive || inStaticDemo;
      const netIncomeDisabled = inStaticDemo;
      const p1RetAgeInactive = Boolean(defs.isP1Retired || activeWiMode === "solve_age");
      const p2RetAgeInactive = Boolean(defs.isP2Retired || activeWiMode === "solve_age");
      const p1RetAgeDisabled = p1RetAgeInactive || inStaticDemo;
      const p2RetAgeDisabled = p2RetAgeInactive || inStaticDemo;
      const retWrapInactive =
        (defs.hasPartner ? p1RetAgeInactive && p2RetAgeInactive : p1RetAgeInactive) ||
        inStaticDemo;
      const swrDisabled = inStaticDemo;
      let retAgeHintText = "";
      if (activeWiMode === "solve_age") {
        retAgeHintText = "Inactive — solved from spending target";
      } else if (defs.hasPartner && p1RetAgeInactive && !p2RetAgeInactive) {
        retAgeHintText = `${owners.p1} already retired`;
      } else if (defs.hasPartner && !p1RetAgeInactive && p2RetAgeInactive) {
        retAgeHintText = `${owners.p2} already retired`;
      } else if (p1RetAgeInactive) {
        retAgeHintText = "Inactive while Retired";
      }
      const retPairHtml = defs.hasPartner
        ? `<div class="what-if-inline-pair">
            <input type="number" id="whatif-ret-age" ${WC.bounds.attrs(
              "retirement_age"
            )} value="${escapeHtml(draft.retirement_age)}" aria-label="${escapeHtml(
              owners.p1
            )} retirement age" aria-describedby="whatif-ret-age-hint"${
              p1RetAgeDisabled ? " disabled" : ""
            }>
            <input type="number" id="whatif-spouse-ret-age" ${WC.bounds.attrs(
              "retirement_age"
            )} value="${escapeHtml(draft.spouse_retirement_age)}" aria-label="${escapeHtml(
              owners.p2
            )} retirement age" aria-describedby="whatif-ret-age-hint"${
              p2RetAgeDisabled ? " disabled" : ""
            }>
          </div>`
        : `<input type="number" id="whatif-ret-age" ${WC.bounds.attrs(
            "retirement_age"
          )} value="${escapeHtml(
            draft.retirement_age
          )}" aria-describedby="whatif-ret-age-hint"${p1RetAgeDisabled ? " disabled" : ""}>`;
      leversHtml = `
        <div class="what-if-mode-bar" id="whatif-planning-mode-field-wrap">
          <label for="whatif-planning-mode">Planning mode</label>
          <select id="whatif-planning-mode" data-action="change-whatif-planning-mode">
            <option value="solve_age" ${
              activeWiMode === "solve_age" ? "selected" : ""
            }>Target spend → solve age</option>
            <option value="solve_spend" ${
              activeWiMode === "solve_spend" ? "selected" : ""
            }>Target age → solve spend</option>
            <option value="fixed_both" ${
              activeWiMode === "fixed_both" ? "selected" : ""
            }>Enter both age &amp; spend</option>
          </select>
        </div>
        <div class="what-if-levers-grid">
          <div class="form-field${
            spendDisabled ? " is-mode-inactive" : ""
          }" id="whatif-annual-spend-field-wrap">
            <label for="whatif-annual-spend">Planned retirement spending ($/yr)</label>
            <input type="number" id="whatif-annual-spend" ${WC.bounds.attrs(
              "monetary_annual"
            )} value="${escapeHtml(
              draft.annual_spending
            )}" aria-describedby="whatif-annual-spend-hint"${spendDisabled ? " disabled" : ""}>
            <span class="field-hint" id="whatif-annual-spend-hint"${
              spendInactive ? "" : " hidden"
            }>${spendInactive ? "Inactive — solved from withdrawal rate" : ""}</span>
          </div>
          <div class="form-field${
            netIncomeDisabled ? " is-mode-inactive" : ""
          }" id="whatif-net-income-field-wrap">
            <label for="whatif-net-income">Net take-home pay ($/yr)</label>
            <input type="number" id="whatif-net-income" ${WC.bounds.attrs(
              "monetary_annual"
            )} value="${escapeHtml(draft.net_take_home_pay)}"${netIncomeDisabled ? " disabled" : ""}>
          </div>
          <div class="form-field${
            retWrapInactive ? " is-mode-inactive" : ""
          }" id="whatif-ret-age-field-wrap">
            <label for="whatif-ret-age">${
              defs.hasPartner
                ? `Retirement ages (${escapeHtml(owners.p1)} / ${escapeHtml(owners.p2)})`
                : "Planned retirement age"
            }</label>
            ${retPairHtml}
            <span class="field-hint" id="whatif-ret-age-hint"${
              retAgeHintText ? "" : " hidden"
            }>${escapeHtml(retAgeHintText)}</span>
          </div>
          <div class="form-field${
            swrDisabled ? " is-mode-inactive" : ""
          }" id="whatif-swr-field-wrap">
            <label for="whatif-swr">Target withdrawal rate (%)</label>
            <input type="number" id="whatif-swr" ${WC.bounds.attrs(
              "swr_target_pct"
            )} value="${escapeHtml(draft.swr_target_pct)}"${swrDisabled ? " disabled" : ""}>
          </div>
        </div>
      `;
    } else {
      const rawRetWiMode = String(
        draft.retirement_planning_mode || defs.retirement_planning_mode || "fixed_both"
      )
        .trim()
        .toLowerCase();
      const activeWiMode = rawRetWiMode === "solve_spend" ? "solve_spend" : "fixed_both";
      const swrInactive = activeWiMode !== "solve_spend";
      const spendInactive = activeWiMode === "solve_spend";
      const swrDisabled = swrInactive || inStaticDemo;
      const spendDisabled = spendInactive || inStaticDemo;
      const ssDisabled = inStaticDemo;
      const endAgeDisabled = inStaticDemo;
      const eventDisabled = inStaticDemo;
      const ssPairHtml = defs.hasPartner
        ? `<div class="what-if-inline-pair">
            <input type="number" id="whatif-ss-age" ${WC.bounds.attrs(
              "ss_claim_age"
            )} value="${escapeHtml(draft.ss_claim_age)}" aria-label="${escapeHtml(
              owners.p1
            )} Social Security start age"${ssDisabled ? " disabled" : ""}>
            <input type="number" id="whatif-spouse-ss-age" ${WC.bounds.attrs(
              "ss_claim_age"
            )} value="${escapeHtml(draft.spouse_ss_claim_age)}" aria-label="${escapeHtml(
              owners.p2
            )} Social Security start age"${ssDisabled ? " disabled" : ""}>
          </div>`
        : `<input type="number" id="whatif-ss-age" ${WC.bounds.attrs(
            "ss_claim_age"
          )} value="${escapeHtml(draft.ss_claim_age)}"${ssDisabled ? " disabled" : ""}>`;
      const endAgePairHtml = defs.hasPartner
        ? `<div class="what-if-inline-pair">
            <input type="number" id="whatif-plan-end-age" ${WC.bounds.attrs(
              "plan_end_age"
            )} value="${escapeHtml(draft.plan_end_age)}" aria-label="${escapeHtml(
              owners.p1
            )} plan through age"${endAgeDisabled ? " disabled" : ""}>
            <input type="number" id="whatif-spouse-plan-end-age" ${WC.bounds.attrs(
              "plan_end_age"
            )} value="${escapeHtml(draft.spouse_plan_end_age)}" aria-label="${escapeHtml(
              owners.p2
            )} plan through age"${endAgeDisabled ? " disabled" : ""}>
          </div>`
        : `<input type="number" id="whatif-plan-end-age" ${WC.bounds.attrs(
            "plan_end_age"
          )} value="${escapeHtml(draft.plan_end_age)}"${endAgeDisabled ? " disabled" : ""}>`;
      leversHtml = `
        <div class="what-if-mode-bar" id="whatif-planning-mode-field-wrap">
          <label for="whatif-planning-mode">Planning mode</label>
          <select id="whatif-planning-mode" data-action="change-whatif-planning-mode">
            <option value="fixed_both" ${
              activeWiMode === "fixed_both" ? "selected" : ""
            }>Spending budget ($/yr)</option>
            <option value="solve_spend" ${
              activeWiMode === "solve_spend" ? "selected" : ""
            }>Withdrawal rate → spend</option>
          </select>
          <div class="what-if-mode-swr-inline${
            swrDisabled ? " is-mode-inactive" : ""
          }" id="whatif-swr-field-wrap">
            <label for="whatif-swr">Withdrawal rate (%)</label>
            <input type="number" id="whatif-swr" ${WC.bounds.attrs(
              "swr_target_pct"
            )} value="${escapeHtml(draft.swr_target_pct)}"${swrDisabled ? " disabled" : ""}>
          </div>
        </div>
        <div class="what-if-levers-grid">
          <div class="form-field${
            spendDisabled ? " is-mode-inactive" : ""
          }" id="whatif-annual-spend-field-wrap">
            <label for="whatif-annual-spend">Annual retirement spending ($/yr)</label>
            <input type="number" id="whatif-annual-spend" ${WC.bounds.attrs(
              "monetary_annual"
            )} value="${escapeHtml(
              draft.annual_spending
            )}" aria-describedby="whatif-annual-spend-hint"${spendDisabled ? " disabled" : ""}>
            <span class="field-hint" id="whatif-annual-spend-hint"${
              spendInactive ? "" : " hidden"
            }>${spendInactive ? "Inactive — solved from withdrawal rate" : ""}</span>
          </div>
          <div class="form-field${
            ssDisabled ? " is-mode-inactive" : ""
          }" id="whatif-ss-age-field-wrap">
            <div class="field-label-row">
              <label for="whatif-ss-age">${
                defs.hasPartner
                  ? `Social Security ages (${escapeHtml(owners.p1)} / ${escapeHtml(owners.p2)})`
                  : "Social Security start age (62–70)"
              }</label>
              <button type="button" class="btn-link ss-sweep-jump-btn" data-action="open-ss-claiming-sweep">Open 62–70 Sweep ↓</button>
            </div>
            ${ssPairHtml}
          </div>
          <div class="form-field${
            endAgeDisabled ? " is-mode-inactive" : ""
          }" id="whatif-plan-end-age-field-wrap">
            <label for="whatif-plan-end-age">${
              defs.hasPartner
                ? `Plan through ages (${escapeHtml(owners.p1)} / ${escapeHtml(owners.p2)})`
                : "Plan through age"
            }</label>
            ${endAgePairHtml}
          </div>
          <div class="form-field${
            eventDisabled ? " is-mode-inactive" : ""
          }" id="whatif-event-field-wrap">
            <label for="whatif-event-amount">One-time windfall / outlay (±$ in year)</label>
            <div class="what-if-event-row">
              <input
                type="number"
                id="whatif-event-amount"
                ${WC.bounds.attrs("whatif_event_amount")}
                value="${escapeHtml(draft.event_amount)}"
                placeholder="±$ e.g. -45000"
                aria-label="One-time windfall or outlay dollar amount"${eventDisabled ? " disabled" : ""}
              >
              <input
                type="number"
                id="whatif-event-year"
                ${WC.bounds.attrs("whatif_event_year")}
                value="${escapeHtml(draft.event_year)}"
                aria-label="One-time event calendar year"${eventDisabled ? " disabled" : ""}
              >
              <input
                type="text"
                id="whatif-event-name"
                ${WC.bounds.attrs("whatif_event_name")}
                value="${escapeHtml(draft.event_name)}"
                placeholder="Label"
                aria-label="One-time event label"${eventDisabled ? " disabled" : ""}
              >
            </div>
          </div>
        </div>
      `;
    }

    let deltaHtml = "";
    if (hasResult) {
      const bSlice = wiRes.baseline[modeKey] || wiRes.baseline.real;
      const wSlice = wiRes.what_if[modeKey] || wiRes.what_if.real;
      const bAcc = bSlice.accumulation || {};
      const wAcc = wSlice.accumulation || {};
      const bDec = bSlice.decumulation || {};
      const wDec = wSlice.decumulation || {};

      const fmtYrs = (v, reached, targetFi) =>
        Number(targetFi ?? 1) <= 0
          ? "—"
          : reached || v === 0
          ? "Reached"
          : v !== null && v !== undefined
          ? `${P.formatYearsReadout(v)} yrs`
          : "45+ yrs";

      const fmtPpDelta = (afterVal, beforeVal, higherIsBetter = true) => {
        const d = Number(afterVal || 0) - Number(beforeVal || 0);
        if (Math.abs(d) < 0.05) return { cls: "", text: "No change" };
        const sign = d > 0 ? "+" : "";
        const good = higherIsBetter ? d > 0 : d < 0;
        return { cls: good ? "text-green" : "text-red", text: `${sign}${d.toFixed(1)} pp` };
      };

      const fmtMoneyDelta = (afterVal, beforeVal, higherIsBetter = true, suffix = "") => {
        const d = Number(afterVal || 0) - Number(beforeVal || 0);
        if (Math.abs(d) < 1) return { cls: "", text: "No change" };
        const good = higherIsBetter ? d > 0 : d < 0;
        return {
          cls: good ? "text-green" : "text-red",
          text: `${fmtSignedCurrency(d)}${suffix}`,
        };
      };

      let cards = [];
      if (!wiRes.effectively_retired) {
        const bYrsNum = bAcc.already_fi ? 0 : Number(bAcc.median_years_to_fi ?? 46);
        const wYrsNum = wAcc.already_fi ? 0 : Number(wAcc.median_years_to_fi ?? 46);
        const yrsDiff = wYrsNum - bYrsNum;
        const yrsDeltaObj =
          Math.abs(yrsDiff) < 0.05
            ? { cls: "", text: "No change" }
            : {
                cls: yrsDiff < 0 ? "text-green" : "text-red",
                text: `${yrsDiff > 0 ? "+" : ""}${yrsDiff.toFixed(1)} yrs`,
              };
        const fiDelta = fmtMoneyDelta(wAcc.target_fi_number, bAcc.target_fi_number, false);
        const savDelta = fmtMoneyDelta(wAcc.annual_savings, bAcc.annual_savings, true, "/yr");
        const survDelta = fmtPpDelta(wDec.survival_rate_pct, bDec.survival_rate_pct, true);
        cards = [
          {
            label: "Median Time to FI",
            vals: `${fmtYrs(
              bAcc.median_years_to_fi,
              bAcc.already_fi,
              bAcc.target_fi_number
            )} → ${fmtYrs(
              wAcc.median_years_to_fi,
              wAcc.already_fi,
              wAcc.target_fi_number
            )}`,
            delta: yrsDeltaObj,
          },
          {
            label: "Target FI Nest Egg",
            vals: `${fmtCurrency(bAcc.target_fi_number)} → ${fmtCurrency(wAcc.target_fi_number)}`,
            delta: fiDelta,
          },
          {
            label: "Annual Net Savings",
            vals: `${fmtCurrency(bAcc.annual_savings)}/yr → ${fmtCurrency(wAcc.annual_savings)}/yr`,
            delta: savDelta,
          },
          {
            label: "Retirement Plan Survival",
            vals: `${fmtPct(bDec.survival_rate_pct, 1)} → ${fmtPct(wDec.survival_rate_pct, 1)}`,
            delta: survDelta,
          },
        ];
      } else {
        const survDelta = fmtPpDelta(wDec.survival_rate_pct, bDec.survival_rate_pct, true);
        const endDelta = fmtMoneyDelta(
          wDec.median_ending_wealth,
          bDec.median_ending_wealth,
          true
        );
        const r0Delta = fmtPpDelta(
          wDec.zero_vol_breakeven_return_pct,
          bDec.zero_vol_breakeven_return_pct,
          false
        );
        const taxDelta = fmtMoneyDelta(
          wDec.lifetime_tax_optimal,
          bDec.lifetime_tax_optimal,
          false
        );
        cards = [
          {
            label: "Plan Survival Probability",
            vals: `${fmtPct(bDec.survival_rate_pct, 1)} → ${fmtPct(wDec.survival_rate_pct, 1)}`,
            delta: survDelta,
          },
          {
            label: "Median Ending Portfolio",
            vals: `${fmtCurrency(bDec.median_ending_wealth)} → ${fmtCurrency(
              wDec.median_ending_wealth
            )}`,
            delta: endDelta,
          },
          {
            label: "Breakeven Return (r₀)",
            vals: `${fmtPct(bDec.zero_vol_breakeven_return_pct, 1)} → ${fmtPct(
              wDec.zero_vol_breakeven_return_pct,
              1
            )}`,
            delta: r0Delta,
          },
          {
            label: "Lifetime Taxes Paid",
            vals: `${fmtCurrency(bDec.lifetime_tax_optimal)} → ${fmtCurrency(
              wDec.lifetime_tax_optimal
            )}`,
            delta: taxDelta,
          },
        ];
      }

      const notes = Array.isArray(wiRes.persistence_notes) ? wiRes.persistence_notes : [];
      const noteText =
        notes.length > 0
          ? `1-to-1 plan updates if applied: ${notes.join(" ")}`
          : "No profile or Big Purchase fields differ from your current saved plan.";

      deltaHtml = `
        <div class="what-if-delta-strip" id="what-if-delta-strip" role="status">
          ${cards
            .map(
              (c) => `
            <div class="what-if-delta-card">
              <span class="what-if-delta-label">${escapeHtml(c.label)}</span>
              <span class="what-if-delta-values">${escapeHtml(c.vals)}</span>
              <span class="what-if-delta-change ${c.delta.cls}">${escapeHtml(c.delta.text)}</span>
            </div>`
            )
            .join("")}
        </div>
        <p class="what-if-apply-note" id="what-if-apply-note">${escapeHtml(noteText)}</p>
      `;
    }

    return `
      <section
        id="what-if-drawer"
        class="what-if-drawer"
        aria-label="What-If scenario comparison"
        ${S.WHAT_IF_DRAWER_OPEN ? "" : "hidden"}
      >
        ${staticDemoNoteHtml}
        <div class="dialog-error-banner" id="what-if-error" role="alert" hidden></div>
        ${leversHtml}
        <div class="what-if-actions-bar">
          <span class="field-hint">${
            inStaticDemo
              ? "Stateless browser preview — saving or applying changes requires the local app."
              : "Stateless preview — your saved SQLite plan stays untouched until you save a copy or apply."
          }</span>
          <div class="button-row">
            <button type="button" class="btn btn-sm" id="btn-what-if-reset">Reset</button>
            <button type="button" class="btn btn-primary btn-sm" id="btn-run-what-if">Run What-If</button>
            <button type="button" class="btn btn-sm" id="btn-what-if-save-datafile" ${
              hasResult && !inStaticDemo ? "" : "disabled"
            }>Save as New Data File…</button>
            <button type="button" class="btn btn-sm" id="btn-what-if-apply" ${
              hasResult && !inStaticDemo ? "" : "disabled"
            }>Apply to Plan</button>
          </div>
        </div>
        ${deltaHtml}
      </section>
    `;
  }

  async function onStateUpdated({ payload, resetDirtyForms }) {
    const nextSlug = String(payload?.datafiles?.active_slug || "my_household");
    const saved = getSavedProfileDefaults(payload);
    const slugChanged = Boolean(
      S.LAST_SAVED_PROFILE_SNAPSHOT.slug && S.LAST_SAVED_PROFILE_SNAPSHOT.slug !== nextSlug
    );
    if (slugChanged) {
      P.cancelActiveSsSweepStream?.({ silent: true });
      P.resetSsSweepUiState?.({ resetOpenState: true });
      S.WHAT_IF_DRAWER_OPEN = false;
      resetOverrides();
      S.LAST_SAVED_PROFILE_SNAPSHOT = { slug: nextSlug, ...saved };
      return;
    }
    if (resetDirtyForms && !S.SS_SWEEP_STREAMING) {
      P.resetSsSweepUiState?.();
    }
    const nextRev = Number(payload?.system_state?.state_revision || WC.state.revision || 0);
    if (
      resetDirtyForms ||
      (WC.state.whatIfResult &&
        WC.state.whatIfSourceRevision > 0 &&
        nextRev > WC.state.whatIfSourceRevision)
    ) {
      WC.state.whatIfResult = null;
      WC.state.whatIfSourceRevision = 0;
    }
    if (resetDirtyForms) {
      S.WHAT_IF_DRAFT = null;
      S.WHAT_IF_DIRTY_KEYS = new Set();
    }

    for (const key of ["retirement_return_basis", "optimization_goal", "return_haircut"]) {
      const prevSaved = S.LAST_SAVED_PROFILE_SNAPSHOT[key];
      if ((prevSaved !== null && prevSaved !== saved[key]) || S.PROJ_OVERRIDES[key] === saved[key]) {
        S.PROJ_OVERRIDES[key] = null;
      }
    }
    if (
      S.PROJ_OVERRIDES.retirement_return_basis &&
      String(S.PROJ_OVERRIDES.retirement_return_basis).startsWith("saved:")
    ) {
      const wantId = String(S.PROJ_OVERRIDES.retirement_return_basis).slice(6);
      const savedList = Array.isArray(payload?.saved_strategies) ? payload.saved_strategies : [];
      if (!savedList.some((s) => String(s?.id || "") === wantId)) {
        S.PROJ_OVERRIDES.retirement_return_basis = null;
      }
    }
    S.LAST_SAVED_PROFILE_SNAPSHOT = { slug: nextSlug, ...saved };
    if (S.WHAT_IF_DRAFT && payload) {
      getWhatIfDraft(payload);
    }

    const active = getActiveBackendOverrides(payload);
    if (Object.keys(active).length === 0) {
      S.PREVIEW_FETCH_SEQ += 1;
      WC.state.projectionsPreviewPayload = null;
      return;
    }
    const seq = ++S.PREVIEW_FETCH_SEQ;
    try {
      const preview = await fetchProjectionsPreviewPayload(active);
      if (seq === S.PREVIEW_FETCH_SEQ) {
        WC.state.projectionsPreviewPayload = preview;
      }
    } catch (_) {
      if (seq === S.PREVIEW_FETCH_SEQ) {
        WC.state.projectionsPreviewPayload = null;
      }
    }
  }

  async function applyProjectionsBackendOverride(busyLabel) {
    const active = getActiveBackendOverrides(WC.state.payload);
    if (Object.keys(active).length === 0) {
      S.PREVIEW_FETCH_SEQ += 1;
      WC.state.projectionsPreviewPayload = null;
      P.rerenderProjectionsTab();
      return;
    }
    const seq = ++S.PREVIEW_FETCH_SEQ;
    await withGlobalBusy(busyLabel, async () => {
      const preview = await fetchProjectionsPreviewPayload(active);
      if (seq === S.PREVIEW_FETCH_SEQ) {
        WC.state.projectionsPreviewPayload = preview;
        P.rerenderProjectionsTab();
      }
    });
  }

  P.OPTIMIZATION_GOAL_LABELS = OPTIMIZATION_GOAL_LABELS;
  Object.assign(P, {
    getEffectiveProjectionsPayload,
    getSavedProfileDefaults,
    getActiveBackendOverrides,
    hasSaveableOverrides,
    hasAnyToolbarOverride,
    fetchProjectionsPreviewPayload,
    resetOverrides,
    resolveWhatIfBaselineDefaults,
    markWhatIfFieldDirtyByElement,
    getWhatIfDraft,
    syncWhatIfDraftFromDom,
    buildWhatIfRequestPayload,
    renderWhatIfDrawerHtml,
    onStateUpdated,
    applyProjectionsBackendOverride,
  });
})();
