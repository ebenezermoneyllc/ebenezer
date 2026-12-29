/**
 * Ebenezer Money Social Security Claiming Age Sweep (`projections/proj_ss_sweep.js`)
 *
 * Non-blocking SSE streaming heatmap (ages 62–70 for 1-person and 2-person plans),
 * dynamic `WC.viz().semantic` diverging tints, 3-state provenance & drift banner,
 * stop/resume partial controls, and 1-click What-If loading.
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
    currency: fmtCurrency,
    signedCurrency: fmtSignedCurrency,
  } = WC.fmt;
  const { showNotice, initPopovers } = WC.ui;
  const { getOwnerLabels } = WC.domain;
  const S = (P.state = P.state || {});

  const DEFAULT_AGES = Object.freeze([62, 63, 64, 65, 66, 67, 68, 69, 70]);
  const OBJECTIVE_LABELS = Object.freeze({
    heirs: "Lifetime Spending + Ending After-Tax Wealth to Heirs",
    self: "Lifetime Spending + Ending Spendable Value",
    roth_bequest: "Lifetime Spending + Ending Wealth to Heirs (Roth Bequest)",
  });
  const ENDING_OBJECTIVE_LABELS = Object.freeze({
    heirs: "Ending After-Tax Wealth to Heirs",
    self: "Ending Spendable Value",
    roth_bequest: "Ending Wealth to Heirs (Roth Bequest)",
  });

  Object.assign(S, {
    SS_SWEEP_ACCORDION_OPEN: Boolean(S.SS_SWEEP_ACCORDION_OPEN),
    SS_SWEEP_USER_COLLAPSED: Boolean(S.SS_SWEEP_USER_COLLAPSED),
    SS_SWEEP_STREAMING: Boolean(S.SS_SWEEP_STREAMING),
    SS_SWEEP_STOPPING: Boolean(S.SS_SWEEP_STOPPING),
    SS_SWEEP_ABORT_CTRL: S.SS_SWEEP_ABORT_CTRL || null,
    SS_SWEEP_LIVE_RUN: S.SS_SWEEP_LIVE_RUN || null,
    SS_SWEEP_METRIC_MODE: S.SS_SWEEP_METRIC_MODE || "delta",
    SS_SWEEP_VIEW_SLOT: S.SS_SWEEP_VIEW_SLOT || "auto",
    SS_SWEEP_CORNER_SCOUTS:
      S.SS_SWEEP_CORNER_SCOUTS !== undefined ? Boolean(S.SS_SWEEP_CORNER_SCOUTS) : true,
    SS_SWEEP_ANCHOR_P1_OVERRIDE: S.SS_SWEEP_ANCHOR_P1_OVERRIDE ?? null,
    SS_SWEEP_ANCHOR_P2_OVERRIDE: S.SS_SWEEP_ANCHOR_P2_OVERRIDE ?? null,
    SS_SWEEP_SELECTED_KEY: S.SS_SWEEP_SELECTED_KEY || null,
    SS_SWEEP_USER_PICKED_CELL: Boolean(S.SS_SWEEP_USER_PICKED_CELL),
    SS_SWEEP_ERROR_MSG: S.SS_SWEEP_ERROR_MSG || "",
    SS_SWEEP_STREAM_SEQ: Number(S.SS_SWEEP_STREAM_SEQ || 0),
  });

  let ELAPSED_TICK_TIMER = null;
  let STOP_FALLBACK_TIMER = null;

  function clampSsAge(rawVal, fallback = 67) {
    const n = Math.round(Number(rawVal));
    if (!Number.isFinite(n)) return fallback;
    return Math.min(70, Math.max(62, n));
  }

  function formatElapsedClock(secRaw) {
    const totalSec = Math.max(0, Math.floor(Number(secRaw || 0)));
    const mins = Math.floor(totalSec / 60);
    const secs = totalSec % 60;
    return `${mins}:${String(secs).padStart(2, "0")}`;
  }

  function stopElapsedTicker() {
    if (ELAPSED_TICK_TIMER !== null) {
      clearInterval(ELAPSED_TICK_TIMER);
      ELAPSED_TICK_TIMER = null;
    }
  }

  function clearStopFallbackTimer() {
    if (STOP_FALLBACK_TIMER !== null) {
      clearTimeout(STOP_FALLBACK_TIMER);
      STOP_FALLBACK_TIMER = null;
    }
  }

  function resolveActiveGoalId(dec, state) {
    const pa = dec?.plan_assumptions || state?.plan_assumptions || {};
    return String(
      S.PROJ_OVERRIDES?.optimization_goal ||
        dec?.saved_ss_sweep?.optimization_goal ||
        pa.optimization_goal ||
        state?.user_profile?.optimization_goal ||
        "heirs"
    );
  }

  function buildFallbackDomain(dec, state) {
    const prof = state?.user_profile || {};
    const ctx = dec?.two_person_context || {};
    const filingStatus = String(prof.filing_status || "married_filing_jointly")
      .trim()
      .toLowerCase();
    const hasPartner = WC.isJointPartnerActive(
      filingStatus,
      Boolean(ctx.has_partner ?? prof.has_partner)
    );
    const age1 = Number(ctx.person_1_age ?? prof.age ?? 48);
    const age2 = Number(ctx.person_2_age ?? prof.spouse_age ?? age1);
    const fra1 = Math.max(0, Number(prof.ss_annual_fra || 0));
    const fra2 = hasPartner ? Math.max(0, Number(prof.spouse_ss_annual_fra || 0)) : 0;
    const cfg1 = clampSsAge(prof.ss_claim_age ?? 67, 67);
    const cfg2 = clampSsAge(prof.spouse_ss_claim_age ?? 67, 67);

    const buildPersonDomain = (curAge, fra, partnerFra, cfgAge) => {
      const hasAnyBenefit = fra > 0 || partnerFra > 0;
      const alreadyClaimed = hasAnyBenefit && curAge > cfgAge;
      const statusByAge = {};
      const eligibleAges = [];
      for (const a of DEFAULT_AGES) {
        if (!hasAnyBenefit) {
          statusByAge[String(a)] = "locked_zero_benefit";
        } else if (alreadyClaimed) {
          statusByAge[String(a)] = "locked_past_claim";
          if (a === cfgAge) eligibleAges.push(a);
        } else if (a < curAge) {
          statusByAge[String(a)] = "ineligible_past";
        } else {
          statusByAge[String(a)] = "eligible";
          eligibleAges.push(a);
        }
      }
      if (!hasAnyBenefit) {
        eligibleAges.push(cfgAge);
      }
      const defAnchor = eligibleAges.includes(cfgAge)
        ? cfgAge
        : eligibleAges[0] || cfgAge;
      return { statusByAge, eligibleAges, defAnchor, hasAnyBenefit };
    };

    const p1Dom = buildPersonDomain(age1, fra1, fra2 * 0.5, cfg1);
    const p2Dom = hasPartner
      ? buildPersonDomain(age2, fra2, fra1 * 0.5, cfg2)
      : { statusByAge: {}, eligibleAges: [], defAnchor: null, hasAnyBenefit: false };

    const anySsConfigured = fra1 > 0 || (hasPartner && fra2 > 0);
    const rawCount = anySsConfigured
      ? hasPartner
        ? p1Dom.eligibleAges.length * p2Dom.eligibleAges.length
        : p1Dom.eligibleAges.length
      : 0;
    const canRun = anySsConfigured && rawCount >= 2;
    const disabledReason = !anySsConfigured
      ? "Enter estimated Social Security at age 67 in Settings to run a 62–70 claiming sweep."
      : !canRun
        ? "All Social Security claiming ages are already past or locked for this household."
        : null;

    return {
      has_partner: hasPartner,
      c1_ages: [...DEFAULT_AGES],
      c2_ages: hasPartner ? [...DEFAULT_AGES] : [],
      c1_eligible_ages: anySsConfigured ? p1Dom.eligibleAges : [],
      c2_eligible_ages: anySsConfigured && hasPartner ? p2Dom.eligibleAges : [],
      c1_status_by_age: p1Dom.statusByAge,
      c2_status_by_age: hasPartner ? p2Dom.statusByAge : {},
      eligible_count: rawCount,
      default_anchor_c1: p1Dom.defAnchor,
      default_anchor_c2: hasPartner ? p2Dom.defAnchor : null,
      can_run_sweep: canRun,
      disabled_reason: disabledReason,
    };
  }

  function resolveSsSweepContainer(dec, state) {
    const raw = dec?.saved_ss_sweep;
    const goalId = resolveActiveGoalId(dec, state);
    if (raw && typeof raw === "object" && raw.domain) {
      return {
        optimization_goal: String(raw.optimization_goal || goalId),
        objective_label: String(
          raw.objective_label || OBJECTIVE_LABELS[goalId] || OBJECTIVE_LABELS.heirs
        ),
        domain: raw.domain,
        complete: raw.complete || null,
        partial: raw.partial || null,
      };
    }
    return {
      optimization_goal: goalId,
      objective_label: OBJECTIVE_LABELS[goalId] || OBJECTIVE_LABELS.heirs,
      domain: buildFallbackDomain(dec, state),
      complete: null,
      partial: null,
    };
  }

  function mutateSavedSsSweepState(mutatorFn) {
    const effState = P.getEffectiveProjectionsPayload(WC.state.payload);
    const targets = [];
    if (effState?.widgets?.decumulation_tax_projection) {
      targets.push(effState);
    }
    if (
      WC.state.payload &&
      WC.state.payload !== effState &&
      WC.state.payload.widgets?.decumulation_tax_projection
    ) {
      const baseGoal = resolveActiveGoalId(
        WC.state.payload.widgets.decumulation_tax_projection,
        WC.state.payload
      );
      const effGoal = resolveActiveGoalId(
        effState?.widgets?.decumulation_tax_projection,
        effState
      );
      if (baseGoal === effGoal) {
        targets.push(WC.state.payload);
      }
    }
    for (const st of targets) {
      const decObj = st.widgets.decumulation_tax_projection;
      if (!decObj.saved_ss_sweep || typeof decObj.saved_ss_sweep !== "object") {
        decObj.saved_ss_sweep = resolveSsSweepContainer(decObj, st);
      }
      mutatorFn(decObj.saved_ss_sweep);
    }
  }

  function snapToEligibleAge(candidateAge, eligibleList, defaultAnchor) {
    const clamped = clampSsAge(candidateAge, clampSsAge(defaultAnchor ?? 67, 67));
    if (!Array.isArray(eligibleList) || eligibleList.length === 0) return clamped;
    const nums = eligibleList.map(Number);
    if (nums.includes(clamped)) return clamped;
    const defClamped = clampSsAge(defaultAnchor, nums[0]);
    return nums.includes(defClamped) ? defClamped : nums[0];
  }

  function resolveToolbarAnchorAges(domain, activeRun, state) {
    const prof = state?.user_profile || {};
    const hasPartner = Boolean(domain.has_partner);
    const dirty = S.WHAT_IF_DIRTY_KEYS instanceof Set ? S.WHAT_IF_DIRTY_KEYS : new Set();

    let rawC1;
    if (S.SS_SWEEP_ANCHOR_P1_OVERRIDE !== null && S.SS_SWEEP_ANCHOR_P1_OVERRIDE !== undefined) {
      rawC1 = S.SS_SWEEP_ANCHOR_P1_OVERRIDE;
    } else if (dirty.has("ss_claim_age") && S.WHAT_IF_DRAFT?.ss_claim_age !== undefined) {
      rawC1 = S.WHAT_IF_DRAFT.ss_claim_age;
    } else if (activeRun?.anchor_c1 !== undefined && activeRun?.anchor_c1 !== null) {
      rawC1 = activeRun.anchor_c1;
    } else {
      rawC1 = domain.default_anchor_c1 ?? prof.ss_claim_age ?? 67;
    }
    const anchorC1 = snapToEligibleAge(rawC1, domain.c1_eligible_ages, domain.default_anchor_c1);

    let rawC2;
    if (S.SS_SWEEP_ANCHOR_P2_OVERRIDE !== null && S.SS_SWEEP_ANCHOR_P2_OVERRIDE !== undefined) {
      rawC2 = S.SS_SWEEP_ANCHOR_P2_OVERRIDE;
    } else if (
      hasPartner &&
      dirty.has("spouse_ss_claim_age") &&
      S.WHAT_IF_DRAFT?.spouse_ss_claim_age !== undefined
    ) {
      rawC2 = S.WHAT_IF_DRAFT.spouse_ss_claim_age;
    } else if (hasPartner && activeRun?.anchor_c2 !== undefined && activeRun?.anchor_c2 !== null) {
      rawC2 = activeRun.anchor_c2;
    } else {
      rawC2 = domain.default_anchor_c2 ?? prof.spouse_ss_claim_age ?? 67;
    }
    const anchorC2 = hasPartner
      ? snapToEligibleAge(rawC2, domain.c2_eligible_ages, domain.default_anchor_c2)
      : clampSsAge(prof.spouse_ss_claim_age ?? 67, 67);

    return { anchorC1, anchorC2 };
  }

  function resolvePersonInactiveReason(statusMap, eligibleAges, isPartnerSlot, hasPartner) {
    if (isPartnerSlot && !hasPartner) {
      return "Inactive — 1-person tax filing";
    }
    const statuses = Object.values(statusMap || {}).map(String);
    if (statuses.length > 0 && statuses.every((s) => s === "locked_zero_benefit")) {
      return "Locked — $0 benefit in Settings";
    }
    if (statuses.includes("locked_past_claim") && eligibleAges.length <= 1) {
      return eligibleAges.length === 1
        ? `Locked — claiming at Age ${eligibleAges[0]}`
        : "Locked — already claiming";
    }
    if (eligibleAges.length === 1) {
      return `Fixed at Age ${eligibleAges[0]}`;
    }
    return "";
  }

  function resolveBestCellKey(activeRun, isNominal) {
    if (!activeRun || !activeRun.cells) return null;
    const explicitKey = isNominal
      ? activeRun.best_key_nominal || activeRun.best_cell_nominal?.key
      : activeRun.best_key_real || activeRun.best_cell_real?.key;
    if (explicitKey && activeRun.cells[explicitKey]) {
      return String(explicitKey);
    }
    const modeKey = isNominal ? "nominal" : "real";
    let bestK = null;
    let bestVal = -Infinity;
    for (const [k, cell] of Object.entries(activeRun.cells)) {
      const v = Number(cell?.[modeKey]?.objective_value);
      if (Number.isFinite(v) && v > bestVal) {
        bestVal = v;
        bestK = k;
      }
    }
    return bestK;
  }

  function nonEligibleCellBadge(c1, c2, domain, hasPartner) {
    const c1Elig = Array.isArray(domain?.c1_eligible_ages)
      ? domain.c1_eligible_ages.map(Number)
      : [];
    const c2Elig = Array.isArray(domain?.c2_eligible_ages)
      ? domain.c2_eligible_ages.map(Number)
      : [];
    const s1 = String(domain?.c1_status_by_age?.[String(c1)] || "eligible");
    const s2 = hasPartner
      ? String(domain?.c2_status_by_age?.[String(c2)] || "eligible")
      : "eligible";
    const p1Blocked = !c1Elig.includes(Number(c1));
    const p2Blocked = hasPartner && !c2Elig.includes(Number(c2));
    if ((p1Blocked && s1 === "ineligible_past") || (p2Blocked && s2 === "ineligible_past")) {
      return "Past";
    }
    if (s1 === "ineligible_past" || (hasPartner && s2 === "ineligible_past")) {
      return "Past";
    }
    return "Locked";
  }

  function buildSsSweepAccordionParts(dec, view, state) {
    const inStaticDemo = Boolean(WC.isStaticDemo?.());
    const owners = getOwnerLabels();
    const container = resolveSsSweepContainer(dec, state);
    const domain = container.domain || buildFallbackDomain(dec, state);
    const hasPartner = Boolean(domain.has_partner);
    const savedComplete = container.complete;
    const savedPartial = container.partial;
    const isStreaming = Boolean(S.SS_SWEEP_STREAMING && S.SS_SWEEP_LIVE_RUN);
    const hasBothSlots = Boolean(savedComplete && savedPartial);

    let activeSlot = "none";
    let activeRun = null;
    if (isStreaming) {
      activeSlot = "live";
      activeRun = S.SS_SWEEP_LIVE_RUN;
    } else if (hasBothSlots) {
      activeSlot = S.SS_SWEEP_VIEW_SLOT === "complete" ? "complete" : "partial";
      activeRun = activeSlot === "complete" ? savedComplete : savedPartial;
    } else if (savedPartial) {
      activeSlot = "partial";
      activeRun = savedPartial;
    } else if (savedComplete) {
      activeSlot = "complete";
      activeRun = savedComplete;
    }

    const shouldOpen = Boolean(
      isStreaming ||
        S.SS_SWEEP_ACCORDION_OPEN ||
        (!S.SS_SWEEP_USER_COLLAPSED && (savedComplete || savedPartial))
    );

    const isNominal = Boolean(view?.isNominal ?? P.isNominalDollarsMode(state));
    const modeKey = isNominal ? "nominal" : "real";
    const dollarsLabel = isNominal ? "Future Nominal $" : "Today's Real $";
    const shortDollarsLabel = isNominal ? "Nominal $" : "Real $";
    const metricMode = S.SS_SWEEP_METRIC_MODE === "total" ? "total" : "delta";
    const activeGoalId = String(
      activeRun?.optimization_goal || container.optimization_goal || "heirs"
    );
    const objectiveLabel = String(
      activeRun?.objective_label ||
        container.objective_label ||
        OBJECTIVE_LABELS[activeGoalId] ||
        OBJECTIVE_LABELS.heirs
    );
    const endingObjectiveLabel =
      ENDING_OBJECTIVE_LABELS[activeGoalId] || ENDING_OBJECTIVE_LABELS.heirs;

    const { anchorC1, anchorC2 } = resolveToolbarAnchorAges(domain, activeRun, state);
    const toolbarAnchorKey = hasPartner ? `${anchorC1}:${anchorC2}` : `${anchorC1}`;
    const runAnchorKey = activeRun?.anchor_key
      ? String(activeRun.anchor_key)
      : toolbarAnchorKey;

    const c1Ages =
      Array.isArray(domain.c1_ages) && domain.c1_ages.length > 0
        ? domain.c1_ages.map(Number)
        : [...DEFAULT_AGES];
    const c2Ages =
      hasPartner
        ? Array.isArray(domain.c2_ages) && domain.c2_ages.length > 0
          ? domain.c2_ages.map(Number)
          : [...DEFAULT_AGES]
        : [];
    const c1EligSet = new Set((domain.c1_eligible_ages || []).map(Number));
    const c2EligSet = new Set((domain.c2_eligible_ages || []).map(Number));

    const p1LockReason = resolvePersonInactiveReason(
      domain.c1_status_by_age,
      domain.c1_eligible_ages || [],
      false,
      hasPartner
    );
    const p2LockReason = resolvePersonInactiveReason(
      domain.c2_status_by_age,
      domain.c2_eligible_ages || [],
      true,
      hasPartner
    );
    const p1SelectInactive = Boolean(
      p1LockReason || !domain.can_run_sweep || inStaticDemo || isStreaming
    );
    const p2SelectInactive = Boolean(
      !hasPartner || p2LockReason || !domain.can_run_sweep || inStaticDemo || isStreaming
    );

    const buildAgeOptionsHtml = (selectedAge, eligSet, hasEligFilter) =>
      DEFAULT_AGES.map((a) => {
        const optDisabled = hasEligFilter && eligSet.size > 0 && !eligSet.has(a);
        return `<option value="${a}"${a === Number(selectedAge) ? " selected" : ""}${
          optDisabled ? " disabled" : ""
        }>Age ${a}</option>`;
      }).join("");

    const p1OptionsHtml = buildAgeOptionsHtml(anchorC1, c1EligSet, true);
    const p2OptionsHtml = buildAgeOptionsHtml(anchorC2, c2EligSet, hasPartner);

    const cellsMap = (activeRun && activeRun.cells) || {};
    const completedKeys = Object.keys(cellsMap);
    const inFlightSet =
      activeRun?.in_flight_keys instanceof Set
        ? activeRun.in_flight_keys
        : new Set(Array.isArray(activeRun?.in_flight_keys) ? activeRun.in_flight_keys : []);
    const eligibleCount = Number(activeRun?.eligible_count ?? domain.eligible_count ?? 0);
    const completedCount = Number(activeRun?.completed_count ?? completedKeys.length);
    const bestKey = resolveBestCellKey(activeRun, isNominal);

    let selectedKey = null;
    if (completedKeys.length > 0) {
      if (S.SS_SWEEP_SELECTED_KEY && cellsMap[S.SS_SWEEP_SELECTED_KEY]) {
        selectedKey = S.SS_SWEEP_SELECTED_KEY;
      } else if (bestKey && cellsMap[bestKey]) {
        selectedKey = bestKey;
      } else if (cellsMap[runAnchorKey]) {
        selectedKey = runAnchorKey;
      } else {
        selectedKey = completedKeys[0];
      }
    }

    const anchorCell = cellsMap[runAnchorKey] || null;
    const anchorObjVal = anchorCell
      ? Number(anchorCell[modeKey]?.objective_value)
      : NaN;
    const hasAnchorVal = Number.isFinite(anchorObjVal);

    const completedDeltas = [];
    if (hasAnchorVal) {
      for (const cell of Object.values(cellsMap)) {
        const v = Number(cell?.[modeKey]?.objective_value);
        if (Number.isFinite(v)) {
          completedDeltas.push(v - anchorObjVal);
        }
      }
    }
    const maxAbsDelta = Math.max(1, ...completedDeltas.map((d) => Math.abs(d)));
    const sem = WC.viz()?.semantic || {};

    const renderSingleCellTd = (c1, c2) => {
      const key = hasPartner ? `${c1}:${c2}` : `${c1}`;
      const cell = cellsMap[key] || null;
      const isCompleted = Boolean(cell && cell[modeKey]);
      const isSolving = !isCompleted && inFlightSet.has(key);
      const isDomainEligible =
        c1EligSet.size > 0 &&
        c1EligSet.has(c1) &&
        (!hasPartner || (c2EligSet.size > 0 && c2EligSet.has(c2)));
      const isSweepable = Boolean(isCompleted || isSolving || isDomainEligible);

      if (!isSweepable) {
        const lockLbl = nonEligibleCellBadge(c1, c2, domain, hasPartner);
        return `<td class="ss-sweep-td is-ineligible"><div class="ss-sweep-cell-locked"><span class="ss-sweep-cell-tag is-locked">${escapeHtml(
          lockLbl
        )}</span></div></td>`;
      }

      const isAnchor = key === runAnchorKey;
      const isBest = Boolean(isCompleted && bestKey && key === bestKey);
      const isSelected = Boolean(isCompleted && selectedKey && key === selectedKey);
      const cellSlice = isCompleted ? cell[modeKey] : null;
      const objVal = cellSlice ? Number(cellSlice.objective_value) : NaN;
      const delta = isCompleted && hasAnchorVal ? objVal - anchorObjVal : NaN;

      let bgStyle = "";
      if (isCompleted && Number.isFinite(delta)) {
        const alpha = 0.08 + 0.26 * Math.min(1, Math.abs(delta) / maxAbsDelta);
        if (delta > 0.5 && sem.green) {
          bgStyle = ` style="background-color:${WC.rgba(sem.green, alpha)};"`;
        } else if (delta < -0.5 && sem.red) {
          bgStyle = ` style="background-color:${WC.rgba(sem.red, alpha)};"`;
        }
      }

      let primaryText = "—";
      if (isCompleted && Number.isFinite(objVal)) {
        if (metricMode === "total" || !hasAnchorVal) {
          primaryText = fmtCurrency(objVal);
        } else if (isAnchor) {
          primaryText = "$0";
        } else {
          primaryText = fmtSignedCurrency(delta);
        }
      } else if (isSolving) {
        primaryText = "Solving…";
      }

      const badgeParts = [];
      if (isAnchor) {
        badgeParts.push('<span class="ss-sweep-cell-tag is-starting">Starting</span>');
      }
      if (isBest) {
        const bestLabel =
          isStreaming || activeRun?.status === "partial" ? "Highest so far" : "Highest";
        badgeParts.push(
          `<span class="ss-sweep-cell-tag is-highest">${escapeHtml(bestLabel)}</span>`
        );
      }
      if (isCompleted && cellSlice?.solvency_passed === false) {
        badgeParts.push('<span class="ss-sweep-cell-tag is-shortfall">Depleted</span>');
      }

      const btnClasses = [
        "ss-sweep-cell-btn",
        isSelected ? "is-selected" : "",
        isAnchor ? "is-anchor" : "",
        isBest ? "is-best" : "",
        isSolving ? "is-solving" : "",
        !isCompleted && !isSolving ? "is-pending" : "",
      ]
        .filter(Boolean)
        .join(" ");

      const pairLabel = hasPartner
        ? `${owners.p1} Age ${c1}, ${owners.p2} Age ${c2}`
        : `${owners.p1} Age ${c1}`;
      const ariaParts = [pairLabel, primaryText];
      if (isAnchor) ariaParts.push("Starting ages");
      if (isBest) ariaParts.push(isStreaming ? "Highest so far" : "Highest");

      return `<td class="ss-sweep-td"><button type="button" class="${btnClasses}" data-ss-sweep-cell="${escapeHtml(
        key
      )}" aria-label="${escapeHtml(ariaParts.join(" · "))}" aria-pressed="${
        isSelected ? "true" : "false"
      }"${isCompleted ? "" : " disabled"}${bgStyle}><span class="ss-sweep-cell-val">${escapeHtml(
        primaryText
      )}</span>${
        badgeParts.length > 0
          ? `<span class="ss-sweep-cell-badges">${badgeParts.join("")}</span>`
          : ""
      }</button></td>`;
    };

    let heatmapTableHtml = "";
    if (hasPartner) {
      const colHeadersHtml = c2Ages
        .map((c2) => `<th scope="col" class="num-col ss-sweep-col-head">Age ${c2}</th>`)
        .join("");
      const bodyRowsHtml = c1Ages
        .map((c1) => {
          const tdsHtml = c2Ages.map((c2) => renderSingleCellTd(c1, c2)).join("");
          return `<tr><th scope="row" class="ss-sweep-row-head">${escapeHtml(
            owners.p1
          )} ${c1}</th>${tdsHtml}</tr>`;
        })
        .join("");
      heatmapTableHtml = `
        <table class="data-table ss-sweep-heatmap-table">
          <thead>
            <tr>
              <th scope="col">${escapeHtml(owners.p1)} ↓ / ${escapeHtml(owners.p2)} →</th>
              ${colHeadersHtml}
            </tr>
          </thead>
          <tbody>${bodyRowsHtml}</tbody>
        </table>
      `;
    } else {
      const colHeadersHtml = c1Ages
        .map((c1) => `<th scope="col" class="num-col ss-sweep-col-head">Age ${c1}</th>`)
        .join("");
      const tdsHtml = c1Ages.map((c1) => renderSingleCellTd(c1, null)).join("");
      heatmapTableHtml = `
        <table class="data-table ss-sweep-heatmap-table">
          <thead>
            <tr>
              <th scope="col">${escapeHtml(owners.p1)} Claiming Age</th>
              ${colHeadersHtml}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row" class="ss-sweep-row-head">${escapeHtml(owners.p1)}</th>
              ${tdsHtml}
            </tr>
          </tbody>
        </table>
      `;
    }

    const partialRemCount = savedPartial
      ? Math.max(
          0,
          Number(savedPartial.eligible_count || domain.eligible_count || 0) -
            Number(savedPartial.completed_count || Object.keys(savedPartial.cells || {}).length)
        )
      : 0;
    const canResumePartial = Boolean(
      savedPartial &&
        partialRemCount > 0 &&
        savedPartial.staleness_diff?.can_resume_partial !== false
    );
    const showResumeBtn = Boolean(canResumePartial && !isStreaming);
    const resumeBtnDisabled = Boolean(!showResumeBtn || inStaticDemo);
    const resumeBtnLabel = `Resume Remaining ${partialRemCount} ${
      partialRemCount === 1 ? "Pair" : "Pairs"
    }`;

    const runBtnDisabled = Boolean(isStreaming || !domain.can_run_sweep || inStaticDemo);
    const stopBtnDisabled = Boolean(!isStreaming || S.SS_SWEEP_STOPPING);
    const hasAnySaved = Boolean(savedComplete || savedPartial);
    const showClearBtn = Boolean(hasAnySaved && !isStreaming);
    const clearBtnDisabled = Boolean(!showClearBtn || inStaticDemo);

    let actionHintText = "";
    if (inStaticDemo) {
      actionHintText =
        "Static browser demo: pre-rendered claiming heatmap cells and Real/Nominal toggles are interactive below; running new sweeps or loading custom What-If ages requires the local app.";
    } else if (!domain.can_run_sweep) {
      actionHintText =
        domain.disabled_reason ||
        "Enter estimated Social Security at age 67 in Settings (with at least two eligible claiming ages) to run a sweep.";
    } else if (isStreaming) {
      actionHintText =
        "Streaming claiming pairs in background — scroll freely and click any solved cell below while outer rings finish.";
    }

    const elapsedSec = isStreaming
      ? Math.max(
          Number(activeRun?.elapsed_sec || 0),
          activeRun?.started_ms ? (Date.now() - Number(activeRun.started_ms)) / 1000 : 0
        )
      : Number(activeRun?.elapsed_sec || 0);
    const progressStatusText = isStreaming
      ? `Testing pair ${completedCount} of ${eligibleCount} (${inFlightSet.size} in progress) · Elapsed ${formatElapsedClock(
          elapsedSec
        )}`
      : "";

    const showSavedBanner = Boolean(!isStreaming && activeRun && (savedComplete || savedPartial));
    const staleness = activeRun?.staleness_diff || {};
    const asOfDate = String(
      staleness.as_of_local_date || activeRun?.as_of_local_date || ""
    ).trim();
    const rawFreshState = String(staleness.freshness_state || "current").toLowerCase();
    const freshState = ["current", "minor_drift", "assumptions_changed"].includes(rawFreshState)
      ? rawFreshState
      : "current";
    const changeItems = Array.isArray(staleness.change_items) ? staleness.change_items : [];
    let bannerHeadline = "";
    if (asOfDate) {
      if (freshState === "assumptions_changed") {
        bannerHeadline = `Data as of ${asOfDate} · Plan assumptions changed`;
      } else if (freshState === "minor_drift") {
        bannerHeadline = `Data as of ${asOfDate} · Minor balance drift`;
      } else {
        bannerHeadline = `Data as of ${asOfDate} · Plan inputs unchanged`;
      }
    }
    const changeItemsHtml =
      changeItems.length > 0
        ? `<ul class="ss-sweep-drift-list">${changeItems
            .map((item) => `<li>${escapeHtml(String(item))}</li>`)
            .join("")}</ul>`
        : "";

    const pDone = Number(
      savedPartial?.completed_count ?? Object.keys(savedPartial?.cells || {}).length
    );
    const pElig = Number(savedPartial?.eligible_count ?? domain.eligible_count ?? 0);
    const cDone = Number(
      savedComplete?.completed_count ?? Object.keys(savedComplete?.cells || {}).length
    );
    const cElig = Number(savedComplete?.eligible_count ?? domain.eligible_count ?? 0);
    const cAsOf = String(
      savedComplete?.staleness_diff?.as_of_local_date || savedComplete?.as_of_local_date || ""
    );

    const selCell = selectedKey ? cellsMap[selectedKey] : null;
    const selSlice = selCell ? selCell[modeKey] : null;
    const hasSelectedCell = Boolean(selCell && selSlice);
    let selPairTitle = "";
    let selDeltaText = "—";
    let selDeltaCls = "";
    let selOutcomeVal = "$0";
    let selSpendVal = "—";
    let selEndingVal = "—";
    let selTaxesVal = "$0";
    let selHealthVal = "$0";
    let selConvVal = "$0";
    let selCrossoverText = "Not reached by plan end";
    let selSolvencyBadgeHtml = "";

    if (hasSelectedCell) {
      selPairTitle = hasPartner
        ? `${owners.p1} Age ${selCell.c1} · ${owners.p2} Age ${selCell.c2}`
        : `${owners.p1} Age ${selCell.c1}`;
      const selObj = Number(selSlice.objective_value || 0);
      selOutcomeVal = fmtCurrency(selObj);
      if (
        selSlice.lifetime_spend_optimal !== undefined &&
        selSlice.lifetime_spend_optimal !== null &&
        Number.isFinite(Number(selSlice.lifetime_spend_optimal))
      ) {
        selSpendVal = fmtCurrency(selSlice.lifetime_spend_optimal);
      }
      const rawEnding =
        selSlice.ending_objective_value ??
        (activeGoalId === "self"
          ? selSlice.retiree_spendable_optimal
          : selSlice.terminal_wealth_optimal);
      if (rawEnding !== undefined && rawEnding !== null && Number.isFinite(Number(rawEnding))) {
        selEndingVal = fmtCurrency(rawEnding);
      }
      if (selectedKey === runAnchorKey) {
        selDeltaText = "$0 (Starting ages)";
      } else if (hasAnchorVal) {
        const d = selObj - anchorObjVal;
        selDeltaText = fmtSignedCurrency(d);
        selDeltaCls = d > 0.5 ? "text-green" : d < -0.5 ? "text-red" : "";
      } else {
        selDeltaText = "Awaiting starting cell";
      }
      selTaxesVal = fmtCurrency(selSlice.lifetime_tax_optimal);
      selHealthVal = fmtCurrency(selSlice.lifetime_health_optimal);
      selConvVal = fmtCurrency(selSlice.total_conversions);
      if (selectedKey === runAnchorKey) {
        selCrossoverText = "Starting ages";
      } else if (
        selCell.crossover_age_vs_anchor !== null &&
        selCell.crossover_age_vs_anchor !== undefined &&
        Number.isFinite(Number(selCell.crossover_age_vs_anchor))
      ) {
        selCrossoverText = `Age ${Math.round(Number(selCell.crossover_age_vs_anchor))}`;
      } else {
        selCrossoverText = "Not reached by plan end";
      }
      selSolvencyBadgeHtml =
        selSlice.solvency_passed === false
          ? `<span class="badge-amber">Depleted${
              selSlice.depleted_age ? ` at Age ${escapeHtml(String(selSlice.depleted_age))}` : ""
            }</span>`
          : '<span class="badge-green">Funded through plan end</span>';
    }

    let summaryBadgesHtml = "";
    if (isStreaming) {
      summaryBadgesHtml = `<span class="badge-amber">Solving ${completedCount}/${eligibleCount}…</span>`;
    } else if (activeRun && activeSlot === "partial") {
      summaryBadgesHtml = `<span class="badge-amber">Partial ${completedCount}/${eligibleCount}</span>${
        asOfDate ? `<span class="badge-muted">Data as of ${escapeHtml(asOfDate)}</span>` : ""
      }`;
    } else if (activeRun && activeSlot === "complete") {
      const sumFreshCls =
        freshState === "assumptions_changed"
          ? "badge-amber"
          : freshState === "current"
            ? "badge-green"
            : "badge-muted";
      summaryBadgesHtml = `<span class="badge-green">${completedCount}/${eligibleCount} solved</span>${
        asOfDate
          ? `<span class="${sumFreshCls}">Data as of ${escapeHtml(asOfDate)}</span>`
          : ""
      }`;
    } else {
      const unitWord = hasPartner ? "pairs" : "ages";
      summaryBadgesHtml = `<span class="badge-muted">${
        domain.can_run_sweep
          ? `${Number(domain.eligible_count || 0)} claiming ${unitWord}`
          : "Configure in Settings"
      }</span>`;
    }

    const runtimeNoteText = hasPartner
      ? `Each claiming pair runs a full multi-year Roth conversion and tax optimization across your local CPU cores (typically 1–3 minutes for ${
          eligibleCount || 81
        } couple pairs; nearby ages and outer corners stream in first while the page stays usable). Finished cells save automatically as they complete—clicking Stop Sweep, reloading, or restarting the app keeps every solved cell for Resume Remaining Pairs without overwriting a prior complete sweep.`
      : `Each claiming age runs a full multi-year Roth conversion and tax optimization across your local CPU cores (typically under 30 seconds for ${
          eligibleCount || 9
        } claiming ages; nearby ages and outer bounds stream in first while the page stays usable). Finished cells save automatically as they complete—clicking Stop Sweep, reloading, or restarting the app keeps every solved cell for Resume Remaining Pairs without overwriting a prior complete sweep.`;

    const summaryInnerHtml = `
      <span>Social Security Claiming Age Sweep (Ages 62–70 · ${escapeHtml(
        shortDollarsLabel
      )})</span>
      <span class="ss-sweep-summary-meta">${summaryBadgesHtml}</span>
    `;

    const bodyInnerHtml = `
      <div class="sub-card-head ss-sweep-header">
        <div>
          <div class="field-label-row">
            <span class="ss-sweep-subtitle">Full-plan Roth conversion, ACA 400% FPL, Medicare IRMAA, state tax &amp; survivor sweep · Objective: <strong>${escapeHtml(
              objectiveLabel
            )}</strong> (${escapeHtml(dollarsLabel)})</span>
            <button
              type="button"
              class="info-popover-btn"
              id="btn-ss-claiming-sweep-info"
              popovertarget="ss-claiming-sweep-popover"
              aria-label="How the Social Security claiming age sweep is modeled"
            >ⓘ</button>
          </div>
          <p class="field-hint ss-sweep-runtime-note" id="ss-sweep-runtime-note">${escapeHtml(
            runtimeNoteText
          )}</p>
          <div
            id="ss-claiming-sweep-popover"
            popover="auto"
            class="eb-popover"
            aria-label="How the Social Security claiming age sweep is modeled"
          >
            <strong>Why Claiming Ages Are Solved Inside Your Full Tax &amp; Retirement Plan</strong>
            <p style="margin:0.35rem 0 0;">
              Standalone Social Security break-even calculators hold taxes and portfolio withdrawals fixed. Here, every eligible claiming pair re-solves your multi-year Roth conversions, pre-65 ACA 400% FPL health tax credits, Medicare IRMAA 2-year lookback surcharges, 50-state tax exemptions, the SSA 50% spousal top-up rule (which earns 0% delayed credits past age 67), and the Single survivor tax-bracket shift if one spouse's horizon ends earlier.
            </p>
            <p style="margin:0.35rem 0 0;">
              <strong>How Each Pair Is Scored:</strong> Every cell sums <strong>Lifetime Retirement Spending</strong> plus your active <strong>Ending Value</strong> (${escapeHtml(
                endingObjectiveLabel
              )}) so variable guardrail spending and early-depletion paths are credited alongside unspent ending wealth (Today's Real $ sums equal purchasing-power dollars across retirement years).
            </p>
            <p style="margin:0.35rem 0 0;">
              <strong>Crossover Age:</strong> Compares a candidate pair's year-by-year cumulative retirement spending plus modeled after-tax wealth trajectory against your starting claiming ages and reports the first primary-person age from which that pair stays ahead through the end of your plan. Conditional simulation from your inputs—not personalized filing advice.
            </p>
          </div>
        </div>
        <div
          class="pill-group ss-sweep-slot-switcher"
          id="ss-sweep-slot-switcher"
          role="group"
          aria-label="Saved claiming sweep view"
          ${hasBothSlots && !isStreaming ? "" : "hidden"}
        >
          <button
            type="button"
            class="pill-btn ${activeSlot === "partial" ? "is-active" : ""}"
            data-ss-sweep-slot="partial"
            aria-pressed="${activeSlot === "partial" ? "true" : "false"}"
          >Partial draft (${pDone}/${pElig})</button>
          <button
            type="button"
            class="pill-btn ${activeSlot === "complete" ? "is-active" : ""}"
            data-ss-sweep-slot="complete"
            aria-pressed="${activeSlot === "complete" ? "true" : "false"}"
          >Last complete (${cDone}/${cElig}${cAsOf ? ` as of ${escapeHtml(cAsOf)}` : ""})</button>
        </div>
      </div>

      <div class="dialog-error-banner" id="ss-sweep-error" role="alert"${
        S.SS_SWEEP_ERROR_MSG ? "" : " hidden"
      }>${escapeHtml(S.SS_SWEEP_ERROR_MSG)}</div>

      <div
        class="ss-sweep-provenance-banner is-${escapeHtml(freshState)}"
        id="ss-sweep-provenance-banner"
        data-freshness-state="${escapeHtml(freshState)}"
        role="status"
        ${showSavedBanner ? "" : "hidden"}
      >
        <div class="ss-sweep-provenance-copy">
          <strong>${escapeHtml(bannerHeadline)}</strong>
          ${changeItemsHtml}
        </div>
        <button
          type="button"
          class="btn btn-sm"
          id="btn-clear-ss-sweep"
          ${showClearBtn ? "" : "hidden"}
          ${clearBtnDisabled ? "disabled" : ""}
        >Clear Saved</button>
      </div>

      <div class="ss-sweep-controls-bar">
        <div class="ss-sweep-anchors-row">
          <div class="ss-sweep-control-group${p1SelectInactive ? " is-mode-inactive" : ""}" id="ss-sweep-anchor-p1-wrap">
            <label for="ss-sweep-anchor-p1">${escapeHtml(owners.p1)} starting age</label>
            <select
              id="ss-sweep-anchor-p1"
              data-action="change-ss-sweep-anchor-p1"
              aria-describedby="ss-sweep-anchor-p1-hint"
              ${p1SelectInactive ? "disabled" : ""}
            >${p1OptionsHtml}</select>
            <span class="field-hint" id="ss-sweep-anchor-p1-hint"${
              p1LockReason ? "" : " hidden"
            }>${escapeHtml(p1LockReason)}</span>
          </div>

          <div class="ss-sweep-control-group${p2SelectInactive ? " is-mode-inactive" : ""}" id="ss-sweep-anchor-p2-wrap">
            <label for="ss-sweep-anchor-p2">${escapeHtml(owners.p2)} starting age</label>
            <select
              id="ss-sweep-anchor-p2"
              data-action="change-ss-sweep-anchor-p2"
              aria-describedby="ss-sweep-anchor-p2-hint"
              ${p2SelectInactive ? "disabled" : ""}
            >${p2OptionsHtml}</select>
            <span class="field-hint" id="ss-sweep-anchor-p2-hint"${
              p2LockReason ? "" : " hidden"
            }>${escapeHtml(p2LockReason)}</span>
          </div>

          <label class="checkbox-row ss-sweep-scouts-label${
            isStreaming || !domain.can_run_sweep || inStaticDemo ? " is-mode-inactive" : ""
          }" for="ss-sweep-corner-scouts">
            <input
              type="checkbox"
              id="ss-sweep-corner-scouts"
              data-action="toggle-ss-sweep-scouts"
              ${S.SS_SWEEP_CORNER_SCOUTS ? "checked" : ""}
              ${isStreaming || !domain.can_run_sweep || inStaticDemo ? "disabled" : ""}
            >
            <span>Test 4 outer corners early (62/62, 62/70, 70/62, 70/70)</span>
          </label>
        </div>

        <div class="ss-sweep-actions-row">
          <div class="pill-group" role="group" aria-label="Claiming sweep cell display metric">
            <button
              type="button"
              class="pill-btn ${metricMode === "delta" ? "is-active" : ""}"
              data-ss-sweep-metric="delta"
              aria-pressed="${metricMode === "delta" ? "true" : "false"}"
            >vs. Starting Ages (Δ$)</button>
            <button
              type="button"
              class="pill-btn ${metricMode === "total" ? "is-active" : ""}"
              data-ss-sweep-metric="total"
              aria-pressed="${metricMode === "total" ? "true" : "false"}"
            >Total Outcome ($)</button>
          </div>

          <div class="button-row ss-sweep-action-buttons">
            <button
              type="button"
              class="btn btn-primary btn-sm"
              id="btn-run-ss-sweep"
              aria-describedby="ss-sweep-runtime-note"
              ${runBtnDisabled ? "disabled" : ""}
            >Run Full Claiming Sweep</button>
            <button
              type="button"
              class="btn btn-sm"
              id="btn-stop-ss-sweep"
              ${stopBtnDisabled ? "disabled" : ""}
            >${S.SS_SWEEP_STOPPING ? "Stopping…" : "Stop Sweep"}</button>
            <button
              type="button"
              class="btn btn-sm"
              id="btn-resume-ss-sweep"
              ${showResumeBtn ? "" : "hidden"}
              ${resumeBtnDisabled ? "disabled" : ""}
            >${escapeHtml(resumeBtnLabel)}</button>
          </div>
        </div>

        <p class="field-hint" id="ss-sweep-action-hint"${
          actionHintText ? "" : " hidden"
        }>${escapeHtml(actionHintText)}</p>
      </div>

      <div class="ss-sweep-progress-wrap" id="ss-sweep-progress-wrap"${
        isStreaming ? "" : " hidden"
      }>
        <div class="ss-sweep-progress-text" id="ss-sweep-progress-status" role="status" aria-live="polite">${escapeHtml(
          progressStatusText
        )}</div>
        <progress
          id="ss-sweep-progress-bar"
          class="busy-progress-bar ss-sweep-progress-bar"
          value="${completedCount}"
          max="${Math.max(1, eligibleCount)}"
          aria-label="Social Security claiming age sweep progress"
        ></progress>
      </div>

      <div
        tabindex="0"
        role="region"
        aria-label="Social Security claiming age optimization heatmap"
        class="table-wrapper is-uncapped ss-sweep-table-wrapper"
      >
        ${heatmapTableHtml}
      </div>

      <div class="ss-sweep-inspection-strip" id="ss-sweep-inspection-strip"${
        hasSelectedCell ? "" : " hidden"
      }>
        <div class="ss-sweep-inspect-head">
          <div class="field-label-row">
            <strong>Selected Claiming Ages: ${escapeHtml(selPairTitle)}</strong>
            ${selSolvencyBadgeHtml}
          </div>
          <button
            type="button"
            class="btn btn-primary btn-sm"
            id="btn-ss-sweep-load-whatif"
            ${!hasSelectedCell || inStaticDemo ? "disabled" : ""}
          >Load into What-If</button>
        </div>
        <div class="ss-sweep-inspect-grid">
          <div class="what-if-delta-card">
            <span class="what-if-delta-label">Modeled Total (Spent + Ending)</span>
            <span class="what-if-delta-values">${escapeHtml(selOutcomeVal)}</span>
          </div>
          <div class="what-if-delta-card">
            <span class="what-if-delta-label">vs. Starting Ages</span>
            <span class="what-if-delta-values ${selDeltaCls}">${escapeHtml(selDeltaText)}</span>
          </div>
          <div class="what-if-delta-card">
            <span class="what-if-delta-label">Lifetime Retirement Spending</span>
            <span class="what-if-delta-values">${escapeHtml(selSpendVal)}</span>
          </div>
          <div class="what-if-delta-card">
            <span class="what-if-delta-label">${escapeHtml(endingObjectiveLabel)}</span>
            <span class="what-if-delta-values">${escapeHtml(selEndingVal)}</span>
          </div>
          <div class="what-if-delta-card">
            <span class="what-if-delta-label">Lifetime Taxes</span>
            <span class="what-if-delta-values">${escapeHtml(selTaxesVal)}</span>
          </div>
          <div class="what-if-delta-card">
            <span class="what-if-delta-label">Lifetime Healthcare</span>
            <span class="what-if-delta-values">${escapeHtml(selHealthVal)}</span>
          </div>
          <div class="what-if-delta-card">
            <span class="what-if-delta-label">Total Conversions</span>
            <span class="what-if-delta-values">${escapeHtml(selConvVal)}</span>
          </div>
          <div class="what-if-delta-card">
            <span class="what-if-delta-label">Crossover Age</span>
            <span class="what-if-delta-values">${escapeHtml(selCrossoverText)}</span>
          </div>
        </div>
      </div>
    `;

    return { shouldOpen, summaryInnerHtml, bodyInnerHtml };
  }

  function renderSsSweepAccordionHtml(dec, view, state) {
    const effState = state || P.getEffectiveProjectionsPayload(WC.state.payload);
    const effDec = dec || effState?.widgets?.decumulation_tax_projection || {};
    const effView = view || P.getActiveDecumulationView(effDec, effState);
    const parts = buildSsSweepAccordionParts(effDec, effView, effState);
    return `
      <details class="eb-accordion" id="ss-claiming-sweep-accordion"${
        parts.shouldOpen ? " open" : ""
      }>
        <summary>${parts.summaryInnerHtml}</summary>
        <div class="eb-accordion-body">${parts.bodyInnerHtml}</div>
      </details>
    `;
  }

  function refreshSsSweepDomInPlace() {
    if (WC.state.activeTab !== "projections") return;
    const accEl = document.getElementById("ss-claiming-sweep-accordion");
    if (!accEl) {
      P.rerenderProjectionsTab?.();
      return;
    }
    const prevWrap = accEl.querySelector(".ss-sweep-table-wrapper");
    const prevScrollLeft = prevWrap ? prevWrap.scrollLeft || 0 : 0;
    const effState = P.getEffectiveProjectionsPayload(WC.state.payload);
    const dec = effState?.widgets?.decumulation_tax_projection || {};
    const view = P.getActiveDecumulationView(dec, effState);
    const parts = buildSsSweepAccordionParts(dec, view, effState);
    if (parts.shouldOpen && !accEl.open) {
      accEl.open = true;
    }
    const sumEl = accEl.querySelector("summary");
    const bodyEl = accEl.querySelector(".eb-accordion-body");
    if (sumEl) sumEl.innerHTML = parts.summaryInnerHtml;
    if (bodyEl) bodyEl.innerHTML = parts.bodyInnerHtml;
    const nextWrap = accEl.querySelector(".ss-sweep-table-wrapper");
    if (nextWrap && prevScrollLeft > 0) {
      nextWrap.scrollLeft = prevScrollLeft;
    }
    initPopovers(accEl);
  }

  async function readSseEventStream(resp, onEvent) {
    const processBlock = (rawBlock) => {
      const lines = rawBlock.split(/\r?\n/);
      let eventName = "message";
      const dataLines = [];
      for (const line of lines) {
        if (!line || line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;
      const rawData = dataLines.join("\n");
      let parsed = null;
      try {
        parsed = JSON.parse(rawData);
      } catch (_) {
        parsed = { detail: rawData };
      }
      onEvent(eventName, parsed);
    };

    let buffer = "";
    const pushText = (chunkText) => {
      buffer += String(chunkText || "").replace(/\r\n/g, "\n");
      let sepIdx = buffer.indexOf("\n\n");
      while (sepIdx !== -1) {
        const block = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        if (block.trim()) processBlock(block);
        sepIdx = buffer.indexOf("\n\n");
      }
    };

    if (resp.body && typeof resp.body.getReader === "function") {
      const reader = resp.body.getReader();
      const DecoderCls =
        (typeof window !== "undefined" && window.TextDecoder) ||
        (typeof TextDecoder !== "undefined" ? TextDecoder : null);
      const decoder = DecoderCls ? new DecoderCls("utf-8") : null;
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          if (typeof value === "string") {
            pushText(value);
          } else if (value && decoder) {
            pushText(decoder.decode(value, { stream: true }));
          }
        }
        if (decoder) {
          const tail = decoder.decode();
          if (tail) pushText(tail);
        }
      } finally {
        try {
          reader.releaseLock();
        } catch (_) {}
      }
    } else {
      const fullText = await resp.text();
      pushText(`${fullText}\n\n`);
    }
    if (buffer.trim()) {
      processBlock(buffer);
    }
  }

  function cancelActiveSsSweepStream({ silent = false } = {}) {
    stopElapsedTicker();
    clearStopFallbackTimer();
    const ctrl = S.SS_SWEEP_ABORT_CTRL;
    S.SS_SWEEP_ABORT_CTRL = null;
    S.SS_SWEEP_STREAMING = false;
    S.SS_SWEEP_STOPPING = false;
    S.SS_SWEEP_LIVE_RUN = null;
    S.SS_SWEEP_STREAM_SEQ += 1;
    if (ctrl && !ctrl.signal?.aborted) {
      try {
        ctrl.abort();
      } catch (_) {}
    }
    if (!silent && !WC.isStaticDemo?.()) {
      void fetch("/api/projections/ss-sweep/cancel", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: "{}",
      }).catch(() => null);
    }
  }

  function resetSsSweepUiState({ resetOpenState = false } = {}) {
    S.SS_SWEEP_ANCHOR_P1_OVERRIDE = null;
    S.SS_SWEEP_ANCHOR_P2_OVERRIDE = null;
    S.SS_SWEEP_SELECTED_KEY = null;
    S.SS_SWEEP_USER_PICKED_CELL = false;
    S.SS_SWEEP_VIEW_SLOT = "auto";
    S.SS_SWEEP_ERROR_MSG = "";
    if (resetOpenState) {
      S.SS_SWEEP_ACCORDION_OPEN = false;
      S.SS_SWEEP_USER_COLLAPSED = false;
    }
  }

  async function startSsSweepStream({ resumePartial = false } = {}) {
    if (WC.isStaticDemo?.() || S.SS_SWEEP_STREAMING) return;
    WC.api.cancelIdleDashboardPrewarm?.();

    const effState = P.getEffectiveProjectionsPayload(WC.state.payload);
    const dec = effState?.widgets?.decumulation_tax_projection || {};
    const container = resolveSsSweepContainer(dec, effState);
    const domain = container.domain;
    if (!domain?.can_run_sweep) return;

    const hasPartner = Boolean(domain.has_partner);
    const seedRun = resumePartial && container.partial ? container.partial : null;
    const { anchorC1, anchorC2 } = resolveToolbarAnchorAges(domain, seedRun, effState);
    const activeOvr = P.getActiveBackendOverrides(WC.state.payload);
    const activeGoal = resolveActiveGoalId(dec, effState);
    const dpPrecision = String(dec.dp_precision || "standard") === "high" ? "high" : "standard";

    const reqBody = {
      anchor_ss_claim_age: Number(anchorC1),
      anchor_spouse_ss_claim_age: hasPartner ? Number(anchorC2) : null,
      include_corner_scouts: Boolean(S.SS_SWEEP_CORNER_SCOUTS),
      resume: Boolean(resumePartial),
      dp_precision: dpPrecision,
      optimization_goal: activeGoal,
      retirement_return_basis: activeOvr.retirement_return_basis || null,
      return_haircut: activeOvr.return_haircut || null,
    };

    const seedCells = seedRun?.cells ? { ...seedRun.cells } : {};
    const anchorKey = seedRun?.anchor_key || (hasPartner ? `${anchorC1}:${anchorC2}` : `${anchorC1}`);
    const ctrl = typeof AbortController === "function" ? new AbortController() : null;
    const seq = ++S.SS_SWEEP_STREAM_SEQ;

    S.SS_SWEEP_ERROR_MSG = "";
    S.SS_SWEEP_ACCORDION_OPEN = true;
    S.SS_SWEEP_USER_COLLAPSED = false;
    S.SS_SWEEP_STREAMING = true;
    S.SS_SWEEP_STOPPING = false;
    S.SS_SWEEP_ABORT_CTRL = ctrl;
    if (!resumePartial) {
      S.SS_SWEEP_SELECTED_KEY = null;
      S.SS_SWEEP_USER_PICKED_CELL = false;
    }
    S.SS_SWEEP_LIVE_RUN = {
      optimization_goal: activeGoal,
      objective_label: container.objective_label,
      status: "streaming",
      anchor_c1: anchorC1,
      anchor_c2: hasPartner ? anchorC2 : null,
      anchor_key: anchorKey,
      best_key_real: seedRun?.best_key_real || null,
      best_key_nominal: seedRun?.best_key_nominal || null,
      has_partner: hasPartner,
      include_corner_scouts: Boolean(S.SS_SWEEP_CORNER_SCOUTS),
      dp_precision: dpPrecision,
      eligible_count: Number(seedRun?.eligible_count || domain.eligible_count || 0),
      completed_count: Object.keys(seedCells).length,
      cells: seedCells,
      ordered_queue_keys: [],
      in_flight_keys: new Set(),
      elapsed_sec: 0,
      started_ms: Date.now(),
    };
    refreshSsSweepDomInPlace();

    stopElapsedTicker();
    if (typeof setInterval === "function") {
      ELAPSED_TICK_TIMER = setInterval(() => {
        if (!S.SS_SWEEP_STREAMING || seq !== S.SS_SWEEP_STREAM_SEQ) {
          stopElapsedTicker();
          return;
        }
        const stEl = document.getElementById("ss-sweep-progress-status");
        const live = S.SS_SWEEP_LIVE_RUN;
        if (stEl && live) {
          const elSec = Math.max(
            Number(live.elapsed_sec || 0),
            live.started_ms ? (Date.now() - Number(live.started_ms)) / 1000 : 0
          );
          stEl.textContent = `Testing pair ${live.completed_count} of ${live.eligible_count} (${live.in_flight_keys.size} in progress) · Elapsed ${formatElapsedClock(
            elSec
          )}`;
        }
      }, 1000);
      if (ELAPSED_TICK_TIMER && typeof ELAPSED_TICK_TIMER.unref === "function") {
        ELAPSED_TICK_TIMER.unref();
      }
    }

    let handledTerminalEvent = false;
    try {
      const resp = await fetch("/api/projections/ss-sweep/stream", {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify(reqBody),
        ...(ctrl ? { signal: ctrl.signal } : {}),
      });

      if (seq !== S.SS_SWEEP_STREAM_SEQ) return;

      if (!resp.ok) {
        let errDetail = `Claiming sweep failed (HTTP ${resp.status})`;
        try {
          const errJson = await resp.json();
          if (errJson?.detail) {
            errDetail =
              typeof errJson.detail === "string"
                ? errJson.detail
                : JSON.stringify(errJson.detail);
          }
        } catch (_) {}
        handledTerminalEvent = true;
        S.SS_SWEEP_STREAMING = false;
        S.SS_SWEEP_STOPPING = false;
        S.SS_SWEEP_ABORT_CTRL = null;
        S.SS_SWEEP_LIVE_RUN = null;
        S.SS_SWEEP_ERROR_MSG = errDetail;
        refreshSsSweepDomInPlace();
        showNotice(errDetail, true);
        return;
      }

      await readSseEventStream(resp, (eventName, data) => {
        if (seq !== S.SS_SWEEP_STREAM_SEQ || !data) return;
        const live = S.SS_SWEEP_LIVE_RUN;

        if (eventName === "meta" && live) {
          if (data.domain) {
            mutateSavedSsSweepState((sv) => {
              sv.domain = data.domain;
              if (data.optimization_goal) sv.optimization_goal = data.optimization_goal;
              if (data.objective_label) sv.objective_label = data.objective_label;
            });
          }
          const resumedMap = { ...live.cells };
          for (const srcCells of [data.existing_cells, data.resumed_cells]) {
            if (Array.isArray(srcCells)) {
              for (const c of srcCells) {
                if (c && c.key) resumedMap[String(c.key)] = c;
              }
            } else if (srcCells && typeof srcCells === "object") {
              Object.assign(resumedMap, srcCells);
            }
          }
          live.cells = resumedMap;
          if (Array.isArray(data.queue)) {
            live.ordered_queue_keys = data.queue
              .map((q) => String(q?.key ?? q ?? ""))
              .filter(Boolean);
          } else if (Array.isArray(data.queue_keys)) {
            live.ordered_queue_keys = data.queue_keys.map(String).filter(Boolean);
          }
          live.anchor_c1 = Number(data.anchor_c1 ?? live.anchor_c1);
          live.anchor_c2 =
            data.anchor_c2 !== undefined ? data.anchor_c2 : live.anchor_c2;
          live.anchor_key = String(data.anchor_key || live.anchor_key);
          live.objective_label = String(data.objective_label || live.objective_label);
          live.eligible_count = Number(data.eligible_count ?? live.eligible_count);
          live.completed_count = Number(
            data.completed_count ?? Object.keys(resumedMap).length
          );
          live.in_flight_keys = Array.isArray(data.in_flight_keys)
            ? new Set(data.in_flight_keys)
            : new Set(
                live.ordered_queue_keys.filter((k) => !live.cells[k]).slice(0, 4)
              );
          live.as_of_local_date = data.as_of_local_date || live.as_of_local_date;
          refreshSsSweepDomInPlace();
        } else if (eventName === "cell" && live) {
          if (data.cell && data.cell.key) {
            live.cells[String(data.cell.key)] = data.cell;
          }
          if (
            data.updated_cells_crossover &&
            typeof data.updated_cells_crossover === "object"
          ) {
            for (const [ck, crossAge] of Object.entries(data.updated_cells_crossover)) {
              if (live.cells[ck]) {
                live.cells[ck].crossover_age_vs_anchor = crossAge;
              }
            }
          }
          live.completed_count = Number(
            data.completed_count ?? Object.keys(live.cells).length
          );
          live.eligible_count = Number(data.eligible_count ?? live.eligible_count);
          live.in_flight_keys = Array.isArray(data.in_flight_keys)
            ? new Set(data.in_flight_keys)
            : new Set(
                (live.ordered_queue_keys || []).filter((k) => !live.cells[k]).slice(0, 4)
              );
          if (data.best_key_real !== undefined) live.best_key_real = data.best_key_real;
          else if (data.best_cell_real?.key) live.best_key_real = data.best_cell_real.key;
          if (data.best_key_nominal !== undefined) {
            live.best_key_nominal = data.best_key_nominal;
          } else if (data.best_cell_nominal?.key) {
            live.best_key_nominal = data.best_cell_nominal.key;
          }
          if (data.elapsed_sec !== undefined) {
            live.elapsed_sec = Number(data.elapsed_sec || 0);
          }
          refreshSsSweepDomInPlace();
        } else if (eventName === "done") {
          handledTerminalEvent = true;
          clearStopFallbackTimer();
          S.SS_SWEEP_STREAMING = false;
          S.SS_SWEEP_STOPPING = false;
          S.SS_SWEEP_ABORT_CTRL = null;
          S.SS_SWEEP_LIVE_RUN = null;
          S.SS_SWEEP_VIEW_SLOT = "complete";
          if (data.state_revision !== undefined) {
            WC.ui.applyLocalRevisionNumber?.(data.state_revision);
          }
          const completedSweep = data.sweep || (data.cells ? data : null);
          if (completedSweep) {
            mutateSavedSsSweepState((sv) => {
              if (data.domain) sv.domain = data.domain;
              sv.optimization_goal =
                completedSweep.optimization_goal || sv.optimization_goal;
              sv.objective_label = completedSweep.objective_label || sv.objective_label;
              sv.complete = completedSweep;
              sv.partial = null;
            });
            if (!S.SS_SWEEP_USER_PICKED_CELL) {
              const isNomNow = P.isNominalDollarsMode(
                P.getEffectiveProjectionsPayload(WC.state.payload)
              );
              S.SS_SWEEP_SELECTED_KEY = resolveBestCellKey(completedSweep, isNomNow);
            }
          }
          refreshSsSweepDomInPlace();
          showNotice("Completed Social Security 62–70 claiming sweep.", false);
        } else if (eventName === "cancelled") {
          handledTerminalEvent = true;
          clearStopFallbackTimer();
          S.SS_SWEEP_STREAMING = false;
          S.SS_SWEEP_STOPPING = false;
          S.SS_SWEEP_ABORT_CTRL = null;
          S.SS_SWEEP_LIVE_RUN = null;
          if (data.state_revision !== undefined) {
            WC.ui.applyLocalRevisionNumber?.(data.state_revision);
          }
          mutateSavedSsSweepState((sv) => {
            if (data.partial !== undefined) sv.partial = data.partial;
            if (data.complete !== undefined) sv.complete = data.complete;
          });
          if (data.partial) {
            S.SS_SWEEP_VIEW_SLOT = "partial";
          }
          refreshSsSweepDomInPlace();
          showNotice("Stopped claiming sweep — partial progress saved.", false);
        } else if (eventName === "error") {
          handledTerminalEvent = true;
          clearStopFallbackTimer();
          S.SS_SWEEP_STREAMING = false;
          S.SS_SWEEP_STOPPING = false;
          S.SS_SWEEP_ABORT_CTRL = null;
          S.SS_SWEEP_LIVE_RUN = null;
          const msg = String(data.detail || "Claiming sweep encountered an error.");
          S.SS_SWEEP_ERROR_MSG = msg;
          refreshSsSweepDomInPlace();
          showNotice(msg, true);
        }
      });
    } catch (err) {
      if (seq !== S.SS_SWEEP_STREAM_SEQ) return;
      const isAbort = Boolean(
        err &&
          (err.name === "AbortError" ||
            String(err.message || "").toLowerCase().includes("abort"))
      );
      const liveSnap = S.SS_SWEEP_LIVE_RUN;
      S.SS_SWEEP_STREAMING = false;
      S.SS_SWEEP_STOPPING = false;
      S.SS_SWEEP_ABORT_CTRL = null;
      S.SS_SWEEP_LIVE_RUN = null;
      if (isAbort) {
        if (!handledTerminalEvent) {
          let syncedFromGet = false;
          try {
            const getRes = await WC.api.request(
              `/api/projections/ss-sweep?optimization_goal=${encodeURIComponent(activeGoal)}`
            );
            const goalEntry = getRes?.by_goal?.[activeGoal];
            if (goalEntry) {
              mutateSavedSsSweepState((sv) => {
                if (getRes.domain) sv.domain = getRes.domain;
                if (goalEntry.partial !== undefined) sv.partial = goalEntry.partial;
                if (goalEntry.complete !== undefined) sv.complete = goalEntry.complete;
              });
              if (goalEntry.partial) S.SS_SWEEP_VIEW_SLOT = "partial";
              syncedFromGet = true;
            }
          } catch (_) {}
          if (!syncedFromGet && liveSnap && Object.keys(liveSnap.cells || {}).length > 0) {
            mutateSavedSsSweepState((sv) => {
              sv.partial = {
                ...liveSnap,
                status: "partial",
                in_flight_keys: [],
                staleness_diff: {
                  as_of_local_date: liveSnap.as_of_local_date || WC.fmt.todayIsoLocal(),
                  today_local_date: WC.fmt.todayIsoLocal(),
                  days_elapsed: 0,
                  freshness_state: "current",
                  can_resume_partial: true,
                  max_balance_drift_pct: 0.0,
                  change_items: [],
                },
              };
            });
            S.SS_SWEEP_VIEW_SLOT = "partial";
          }
          refreshSsSweepDomInPlace();
          showNotice("Stopped claiming sweep — partial progress saved.", false);
        }
      } else {
        const msg = (err && (err.userMessage || err.message)) || String(err);
        S.SS_SWEEP_ERROR_MSG = msg;
        refreshSsSweepDomInPlace();
        showNotice(msg, true);
      }
    } finally {
      if (seq === S.SS_SWEEP_STREAM_SEQ) {
        stopElapsedTicker();
        clearStopFallbackTimer();
        if (S.SS_SWEEP_STREAMING) {
          S.SS_SWEEP_STREAMING = false;
          S.SS_SWEEP_STOPPING = false;
          S.SS_SWEEP_ABORT_CTRL = null;
          S.SS_SWEEP_LIVE_RUN = null;
          refreshSsSweepDomInPlace();
        }
      }
    }
  }

  async function requestStopSsSweep() {
    if (!S.SS_SWEEP_STREAMING || S.SS_SWEEP_STOPPING) return;
    S.SS_SWEEP_STOPPING = true;
    refreshSsSweepDomInPlace();
    const activeCtrl = S.SS_SWEEP_ABORT_CTRL;
    const activeSeq = S.SS_SWEEP_STREAM_SEQ;
    try {
      await WC.api.request("/api/projections/ss-sweep/cancel", {
        method: "POST",
        body: "{}",
      });
    } catch (_) {}
    clearStopFallbackTimer();
    STOP_FALLBACK_TIMER = setTimeout(() => {
      STOP_FALLBACK_TIMER = null;
      if (
        S.SS_SWEEP_STREAMING &&
        activeSeq === S.SS_SWEEP_STREAM_SEQ &&
        activeCtrl &&
        !activeCtrl.signal?.aborted
      ) {
        try {
          activeCtrl.abort();
        } catch (_) {}
      }
    }, 150);
    if (STOP_FALLBACK_TIMER && typeof STOP_FALLBACK_TIMER.unref === "function") {
      STOP_FALLBACK_TIMER.unref();
    }
  }

  async function clearSavedSsSweep() {
    if (WC.isStaticDemo?.() || S.SS_SWEEP_STREAMING) return;
    const effState = P.getEffectiveProjectionsPayload(WC.state.payload);
    const dec = effState?.widgets?.decumulation_tax_projection || {};
    const activeGoal = resolveActiveGoalId(dec, effState);
    const res = await WC.api.request(
      `/api/projections/ss-sweep?optimization_goal=${encodeURIComponent(activeGoal)}&status=all`,
      { method: "DELETE" }
    );
    if (res?.state_revision !== undefined) {
      WC.ui.applyLocalRevisionNumber?.(res.state_revision);
    }
    mutateSavedSsSweepState((sv) => {
      sv.complete = null;
      sv.partial = null;
    });
    S.SS_SWEEP_SELECTED_KEY = null;
    S.SS_SWEEP_USER_PICKED_CELL = false;
    S.SS_SWEEP_VIEW_SLOT = "auto";
    S.SS_SWEEP_ERROR_MSG = "";
    refreshSsSweepDomInPlace();
    showNotice("Cleared saved Social Security claiming sweep.", false);
  }

  async function executeWhatIfFromSsSweep(c1, c2) {
    if (WC.isStaticDemo?.()) return false;
    const effState = P.getEffectiveProjectionsPayload(WC.state.payload);
    const { defs, draft } = P.getWhatIfDraft(effState);
    P.syncWhatIfDraftFromDom(effState);
    if (!(S.WHAT_IF_DIRTY_KEYS instanceof Set)) S.WHAT_IF_DIRTY_KEYS = new Set();

    const cleanC1 = clampSsAge(c1, 67);
    draft.ss_claim_age = cleanC1;
    S.WHAT_IF_DIRTY_KEYS.add("ss_claim_age");
    const ssEl = document.getElementById("whatif-ss-age");
    if (ssEl) ssEl.value = String(cleanC1);

    if (defs.hasPartner && c2 !== null && c2 !== undefined) {
      const cleanC2 = clampSsAge(c2, 67);
      draft.spouse_ss_claim_age = cleanC2;
      S.WHAT_IF_DIRTY_KEYS.add("spouse_ss_claim_age");
      const spSsEl = document.getElementById("whatif-spouse-ss-age");
      if (spSsEl) spSsEl.value = String(cleanC2);
    }

    S.WHAT_IF_DRAWER_OPEN = true;
    const errEl = document.getElementById("what-if-error");
    if (errEl) {
      errEl.hidden = true;
      errEl.textContent = "";
    }

    const reqPayload = P.buildWhatIfRequestPayload(effState);
    reqPayload.ss_claim_age = cleanC1;
    if (defs.hasPartner && c2 !== null && c2 !== undefined) {
      reqPayload.spouse_ss_claim_age = clampSsAge(c2, 67);
    }

    const ok =
      typeof P.executeWhatIfRequest === "function"
        ? await P.executeWhatIfRequest(reqPayload)
        : false;
    const drawerEl = document.getElementById("what-if-drawer");
    if (drawerEl && typeof drawerEl.scrollIntoView === "function") {
      drawerEl.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    return ok;
  }

  function openSsSweepAccordionAndScroll() {
    S.SS_SWEEP_ACCORDION_OPEN = true;
    S.SS_SWEEP_USER_COLLAPSED = false;
    let accEl = document.getElementById("ss-claiming-sweep-accordion");
    if (!accEl) {
      P.rerenderProjectionsTab?.();
      accEl = document.getElementById("ss-claiming-sweep-accordion");
    }
    if (accEl) {
      accEl.open = true;
      if (typeof accEl.scrollIntoView === "function") {
        accEl.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }
  }

  function handleSsSweepToggle(e) {
    if (e.target && e.target.id === "ss-claiming-sweep-accordion") {
      S.SS_SWEEP_ACCORDION_OPEN = Boolean(e.target.open);
      S.SS_SWEEP_USER_COLLAPSED = !e.target.open;
      return true;
    }
    return false;
  }

  function handleSsSweepChange(e) {
    const action = e.target?.getAttribute?.("data-action");
    if (!action) return false;
    if (action === "change-ss-sweep-anchor-p1") {
      S.SS_SWEEP_ANCHOR_P1_OVERRIDE = clampSsAge(e.target.value, 67);
      refreshSsSweepDomInPlace();
      return true;
    }
    if (action === "change-ss-sweep-anchor-p2") {
      S.SS_SWEEP_ANCHOR_P2_OVERRIDE = clampSsAge(e.target.value, 67);
      refreshSsSweepDomInPlace();
      return true;
    }
    if (action === "toggle-ss-sweep-scouts") {
      S.SS_SWEEP_CORNER_SCOUTS = Boolean(e.target.checked);
      refreshSsSweepDomInPlace();
      return true;
    }
    return false;
  }

  function handleSsSweepClick(e) {
    const target = e.target;
    if (!target || typeof target.closest !== "function") return false;

    if (target.closest('[data-action="open-ss-claiming-sweep"]')) {
      openSsSweepAccordionAndScroll();
      return true;
    }

    const metricBtn = target.closest("[data-ss-sweep-metric]");
    if (metricBtn) {
      S.SS_SWEEP_METRIC_MODE =
        metricBtn.getAttribute("data-ss-sweep-metric") === "total" ? "total" : "delta";
      refreshSsSweepDomInPlace();
      return true;
    }

    const slotBtn = target.closest("[data-ss-sweep-slot]");
    if (slotBtn) {
      S.SS_SWEEP_VIEW_SLOT =
        slotBtn.getAttribute("data-ss-sweep-slot") === "complete" ? "complete" : "partial";
      S.SS_SWEEP_USER_PICKED_CELL = false;
      S.SS_SWEEP_SELECTED_KEY = null;
      refreshSsSweepDomInPlace();
      return true;
    }

    const cellBtn = target.closest("[data-ss-sweep-cell]");
    if (cellBtn) {
      if (cellBtn.disabled) return true;
      const key = cellBtn.getAttribute("data-ss-sweep-cell");
      if (key) {
        S.SS_SWEEP_SELECTED_KEY = key;
        S.SS_SWEEP_USER_PICKED_CELL = true;
        refreshSsSweepDomInPlace();
      }
      return true;
    }

    const runBtn = target.closest("#btn-run-ss-sweep");
    if (runBtn) {
      return runBtn.disabled ? true : startSsSweepStream({ resumePartial: false }).then(() => true);
    }

    const resumeBtn = target.closest("#btn-resume-ss-sweep");
    if (resumeBtn) {
      return resumeBtn.disabled ? true : startSsSweepStream({ resumePartial: true }).then(() => true);
    }

    const stopBtn = target.closest("#btn-stop-ss-sweep");
    if (stopBtn) {
      return stopBtn.disabled ? true : requestStopSsSweep().then(() => true);
    }

    const clearBtn = target.closest("#btn-clear-ss-sweep");
    if (clearBtn) {
      return clearBtn.disabled ? true : clearSavedSsSweep().then(() => true);
    }

    const loadWiBtn = target.closest("#btn-ss-sweep-load-whatif");
    if (loadWiBtn) {
      if (loadWiBtn.disabled) return true;
      const effState = P.getEffectiveProjectionsPayload(WC.state.payload);
      const dec = effState?.widgets?.decumulation_tax_projection || {};
      const container = resolveSsSweepContainer(dec, effState);
      const isStreaming = Boolean(S.SS_SWEEP_STREAMING && S.SS_SWEEP_LIVE_RUN);
      const hasBothSlots = Boolean(container.complete && container.partial);
      const activeRun = isStreaming
        ? S.SS_SWEEP_LIVE_RUN
        : hasBothSlots
          ? S.SS_SWEEP_VIEW_SLOT === "complete"
            ? container.complete
            : container.partial
          : container.partial || container.complete;
      const cellsMap = activeRun?.cells || {};
      const isNom = P.isNominalDollarsMode(effState);
      const selKey =
        (S.SS_SWEEP_SELECTED_KEY && cellsMap[S.SS_SWEEP_SELECTED_KEY] && S.SS_SWEEP_SELECTED_KEY) ||
        resolveBestCellKey(activeRun, isNom) ||
        activeRun?.anchor_key;
      const selCell = selKey ? cellsMap[selKey] : null;
      return selCell ? executeWhatIfFromSsSweep(selCell.c1, selCell.c2).then(() => true) : true;
    }

    return false;
  }

  Object.assign(P, {
    resolveSsSweepContainer,
    renderSsSweepAccordionHtml,
    refreshSsSweepDomInPlace,
    startSsSweepStream,
    requestStopSsSweep,
    cancelActiveSsSweepStream,
    clearSavedSsSweep,
    resetSsSweepUiState,
    executeWhatIfFromSsSweep,
    openSsSweepAccordionAndScroll,
    handleSsSweepToggle,
    handleSsSweepChange,
    handleSsSweepClick,
  });
})();
