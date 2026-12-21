/**
 * Ebenezer Money Settings — Tax, Relocation, Schedule A Deductions & Healthcare Helpers
 * (`settings/settings_tax_and_deductions.js`)
 *
 * Loaded immediately before `tab_settings.js`. Owns:
 *   - State, future-state relocation, and IANA household time-zone `<select>` hydration
 *   - State tax retirement-exemption & relocation hints (`Move year` disabled in place when
 *     `Future state` is blank)
 *   - Schedule A itemized deduction mode (`Pull from register` vs `Custom amounts`) with
 *     disabled-in-place manual override inputs carrying live register / mortgage dollar hints
 *   - Pre-65 ACA health benchmark & 2-year Medicare IRMAA lookback dynamic state
 *   - Validation, payload serialization, and form population for all tax/deduction fields.
 *
 * Zero raw hex or hardcoded rgba literals.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before settings/settings_tax_and_deductions.js");
  }

  const ST = (WC.settings = WC.settings || {});
  const { currency: fmtCurrency, escapeHtml } = WC.fmt;
  const { renderTaxAssumptionsBody } = WC.ui;
  const getStateRatesMap = WC.domain.getStateRatesMap;

  function getRetirementExemptStatesSet() {
    const rtDefs = WC.defaults ? WC.defaults() : {};
    const arr = Array.isArray(rtDefs?.retirement_exempt_income_tax_states)
      ? rtDefs.retirement_exempt_income_tax_states
      : [];
    return new Set(arr.map((c) => String(c || "").trim().toUpperCase()));
  }

  function ensureFutureStateSelectOptions(preferredCode) {
    const sel = document.getElementById("prof-future-state");
    if (!sel) return;
    const stateMap = getStateRatesMap();
    const entries = Object.entries(stateMap);
    if (entries.length === 0) return;
    const prevVal = String(preferredCode !== undefined ? preferredCode : sel.value || "")
      .trim()
      .toUpperCase();
    const sorted = entries
      .slice()
      .sort((a, b) => String(a[1][0]).localeCompare(String(b[1][0])));
    const opts = [
      `<option value=""${prevVal === "" ? " selected" : ""}>No move planned</option>`,
      ...sorted.map(([code, pair]) => {
        const name = Array.isArray(pair) ? pair[0] : code;
        return `<option value="${escapeHtml(code)}"${
          code === prevVal ? " selected" : ""
        }>${escapeHtml(name)} (${escapeHtml(code)})</option>`;
      }),
    ];
    sel.innerHTML = opts.join("");
    sel.value = prevVal && stateMap[prevVal] ? prevVal : "";
  }

  function ensureStateSelectOptions() {
    const sel = document.getElementById("prof-state");
    WC.domain.populateStateSelectOptions(sel, sel?.value || "CO");
    ensureFutureStateSelectOptions();
  }

  function ensureUserTimezoneSelectOptions(preferredTz) {
    const sel = document.getElementById("prof-user-timezone");
    if (!sel) return;
    const rtDefs = WC.defaults ? WC.defaults() : {};
    const commonRaw = Array.isArray(rtDefs?.common_timezones) ? rtDefs.common_timezones : [];
    const ianaRaw = Array.isArray(rtDefs?.iana_timezones) ? rtDefs.iana_timezones : [];
    const defaultTz = String(rtDefs?.default_user_timezone || "America/New_York").trim();
    const commonList =
      commonRaw.length > 0
        ? commonRaw
        : [
            { id: "America/New_York", label: "Eastern — America/New_York" },
            { id: "America/Chicago", label: "Central — America/Chicago" },
            { id: "America/Denver", label: "Mountain — America/Denver" },
            { id: "America/Phoenix", label: "Arizona — America/Phoenix" },
            { id: "America/Los_Angeles", label: "Pacific — America/Los_Angeles" },
            { id: "America/Anchorage", label: "Alaska — America/Anchorage" },
            { id: "Pacific/Honolulu", label: "Hawaii — Pacific/Honolulu" },
            { id: "Europe/London", label: "UK — Europe/London" },
            { id: "Europe/Paris", label: "Central Europe — Europe/Paris" },
            { id: "Asia/Tokyo", label: "Japan — Asia/Tokyo" },
            { id: "Australia/Sydney", label: "Sydney — Australia/Sydney" },
            { id: "UTC", label: "UTC" },
          ];
    const commonIds = new Set(commonList.map((item) => String(item.id)));
    const allIds = ianaRaw.filter((tz) => !commonIds.has(String(tz)));
    const validIds = new Set([...commonIds, ...allIds]);
    const rawCandidate = String(preferredTz || sel.value || defaultTz).trim();
    const resolvedVal = validIds.has(rawCandidate)
      ? rawCandidate
      : validIds.has(defaultTz)
      ? defaultTz
      : "America/New_York";

    const commonHtml = commonList
      .map(
        (item) =>
          `<option value="${escapeHtml(item.id)}"${
            item.id === resolvedVal ? " selected" : ""
          }>${escapeHtml(item.label)}</option>`
      )
      .join("");
    const allHtml =
      allIds.length > 0
        ? `<optgroup label="All Time Zones">${allIds
            .map(
              (tz) =>
                `<option value="${escapeHtml(tz)}"${
                  tz === resolvedVal ? " selected" : ""
                }>${escapeHtml(tz)}</option>`
            )
            .join("")}</optgroup>`
        : "";
    sel.innerHTML = `<optgroup label="Common Time Zones">${commonHtml}</optgroup>${allHtml}`;
    sel.value = resolvedVal;
  }

  function syncStateTaxExemptHint() {
    const sel = document.getElementById("prof-state");
    const hint = document.getElementById("prof-state-tax-hint");
    if (!hint) return;
    const code = String(sel?.value || "").trim().toUpperCase();
    const isExempt = getRetirementExemptStatesSet().has(code);
    if (code === "IA") {
      hint.textContent =
        "Iowa exempts IRA, 401(k), pension, and Social Security retirement income starting at age 55 while taxing regular wages, taxable brokerage interest, and capital gains.";
    } else if (code === "MS" || code === "PA") {
      hint.textContent =
        "Exempts non-penalized IRA, 401(k), pension, and Social Security retirement distributions (age 59½+ or Rule 72(t)) while taxing early non-SEPP withdrawals, regular wages, taxable brokerage interest, and capital gains.";
    } else {
      hint.textContent =
        "Exempts IRA, 401(k), pension, and Social Security retirement income while taxing regular wages, taxable brokerage interest, and capital gains.";
    }
    hint.hidden = !isExempt;
  }

  function resolveLiveRegisterScheduleA(cf) {
    const sa = cf?.schedule_a_deductions && typeof cf.schedule_a_deductions === "object"
      ? cf.schedule_a_deductions
      : {};
    const liab =
      cf?.liability_summary ||
      WC.state.payload?.widgets?.net_worth_buckets?.liability_summary ||
      WC.state.payload?.widgets?.decumulation_tax_projection?.liability_summary ||
      null;
    const mortVec = Array.isArray(liab?.real_deductible_mortgage_interest_by_year)
      ? liab.real_deductible_mortgage_interest_by_year
      : [];
    const yr0Mort = mortVec.length > 0 ? Math.max(0, Number(mortVec[0] || 0)) : 0;
    const hasDedMortLoan =
      Array.isArray(liab?.per_account_payoff) &&
      liab.per_account_payoff.some((a) => Boolean(a && a.is_deductible_mortgage));
    const useStart =
      cf?.cash_flow_source === "starting_estimates" ||
      (cf?.cash_flow_source === "empty" && Boolean(cf?.bootstrap_eligible));
    const startMort = Math.max(
      0,
      Number(
        document.getElementById("prof-starting-mortgage-interest")?.value ||
          sa.starting_mortgage_interest_annual ||
          0
      )
    );
    return {
      propertyTax: Math.max(0, Number(sa.register_property_tax_annual ?? sa.property_tax_annual ?? 0)),
      mortgageInterest: hasDedMortLoan || yr0Mort > 0 ? yr0Mort : useStart ? startMort : 0,
      hasDedMortLoan,
      charitable: Math.max(0, Number(sa.register_charitable_annual ?? sa.charitable_annual ?? 0)),
      medical: Math.max(0, Number(sa.register_medical_annual ?? sa.medical_annual ?? 0)),
      source: String(sa.source || cf?.cash_flow_source || "register_12m"),
    };
  }

  function syncTaxHealthcareAndDeductionsDynamicState({
    setWrapperInactiveState,
    setHintText,
    nowYr,
    p1AgeNum,
    p2AgeNum,
    hasPartner,
    cf,
    threshMonths,
  }) {
    syncStateTaxExemptHint();

    const futStateVal = String(document.getElementById("prof-future-state")?.value || "")
      .trim()
      .toUpperCase();
    const moveYearInactive = !futStateVal;
    setWrapperInactiveState("prof-future-state-year-wrap", moveYearInactive, [
      "prof-future-state-year",
    ]);
    if (moveYearInactive) {
      setHintText(
        "prof-future-state-year-hint",
        "Inactive — select a planned future state to set a move year.",
        true
      );
    } else {
      const stateMap = getStateRatesMap();
      const entry = stateMap[futStateVal];
      const destName = Array.isArray(entry) ? entry[0] : futStateVal;
      const moveYrStr = String(document.getElementById("prof-future-state-year")?.value ?? "").trim();
      setHintText(
        "prof-future-state-year-hint",
        moveYrStr
          ? `Switches state tax brackets to ${destName} (${futStateVal}) starting in ${moveYrStr} and resets local city tax to 0% if leaving your current state.`
          : `Enter the calendar year you plan to move to ${destName} (${futStateVal}) (for example, ${nowYr + 5}).`,
        true
      );
    }

    const itemMode =
      document.getElementById("prof-itemized-deduction-mode")?.value === "custom_override"
        ? "custom_override"
        : "from_register";
    const overridesInactive = itemMode !== "custom_override";
    const liveSa = resolveLiveRegisterScheduleA(cf);

    setWrapperInactiveState("prof-override-property-tax-wrap", overridesInactive, [
      "prof-override-property-tax",
    ]);
    setWrapperInactiveState("prof-override-mortgage-interest-wrap", overridesInactive, [
      "prof-override-mortgage-interest",
    ]);
    setWrapperInactiveState("prof-override-charitable-wrap", overridesInactive, [
      "prof-override-charitable",
    ]);
    setWrapperInactiveState("prof-override-medical-wrap", overridesInactive, [
      "prof-override-medical",
    ]);

    setHintText(
      "prof-itemized-deduction-mode-hint",
      overridesInactive
        ? `Pulling from your register (${fmtCurrency(liveSa.propertyTax)}/yr property tax · ${fmtCurrency(
            liveSa.mortgageInterest
          )}/yr deductible mortgage interest · ${fmtCurrency(
            liveSa.charitable
          )}/yr charitable · ${fmtCurrency(
            liveSa.medical
          )}/yr medical). The tax model compares Schedule A against the standard deduction every year and picks whichever is larger.`
        : "Using your custom Schedule A amounts below instead of register totals. Standard deduction still wins automatically whenever it is larger.",
      true
    );
    setHintText(
      "prof-override-property-tax-hint",
      overridesInactive
        ? `Inactive — pulling ${fmtCurrency(liveSa.propertyTax)}/yr from property tax register entries.`
        : `Custom annual property tax for SALT cap (register currently shows ${fmtCurrency(
            liveSa.propertyTax
          )}/yr).`,
      true
    );
    setHintText(
      "prof-override-mortgage-interest-hint",
      overridesInactive
        ? liveSa.hasDedMortLoan
          ? `Inactive — pulling ${fmtCurrency(
              liveSa.mortgageInterest
            )}/yr from your deductible mortgage loan schedule (auto-steps down and drops to $0 at payoff).`
          : `Inactive — pulling ${fmtCurrency(
              liveSa.mortgageInterest
            )}/yr (mark a Loan account as a deductible mortgage on Accounts to model mortgage interest).`
        : `Custom annual deductible mortgage interest (register schedule currently shows ${fmtCurrency(
            liveSa.mortgageInterest
          )}/yr).`,
      true
    );
    setHintText(
      "prof-override-charitable-hint",
      overridesInactive
        ? `Inactive — pulling ${fmtCurrency(
            liveSa.charitable
          )}/yr from charitable register entries (excluding QCDs).`
        : `Custom annual non-QCD charitable gifts (register currently shows ${fmtCurrency(
            liveSa.charitable
          )}/yr).`,
      true
    );
    setHintText(
      "prof-override-medical-hint",
      overridesInactive
        ? `Inactive — pulling ${fmtCurrency(
            liveSa.medical
          )}/yr from medical and healthcare register entries (deductible above 7.5% of AGI).`
        : `Custom annual medical expenses above 7.5% of AGI (register currently shows ${fmtCurrency(
            liveSa.medical
          )}/yr).`,
      true
    );

    const inactiveStartSa = threshMonths === 0;
    const startSaInactiveMsg = "Inactive — register-only mode (0 months threshold) is selected.";
    for (const [wId, inpId, hId] of [
      ["prof-starting-property-tax-wrap", "prof-starting-property-tax", "prof-starting-property-tax-hint"],
      ["prof-starting-mortgage-interest-wrap", "prof-starting-mortgage-interest", "prof-starting-mortgage-interest-hint"],
      ["prof-starting-charitable-wrap", "prof-starting-charitable", "prof-starting-charitable-hint"],
      ["prof-starting-medical-wrap", "prof-starting-medical", "prof-starting-medical-hint"],
    ]) {
      setWrapperInactiveState(wId, inactiveStartSa, [inpId]);
      setHintText(hId, inactiveStartSa ? startSaInactiveMsg : "", inactiveStartSa);
    }

    const allSenior = p1AgeNum >= 65 && (!hasPartner || p2AgeNum >= 65);
    const acaWrap = document.getElementById("prof-aca-premium-wrap");
    setWrapperInactiveState(acaWrap, allSenior, [document.getElementById("prof-aca-premium")]);

    const acaHintEl = document.getElementById("prof-aca-premium-hint");
    if (acaHintEl) {
      if (allSenior) {
        acaHintEl.textContent = "Inactive — all household members are 65+ (Medicare)";
      } else {
        const hhRaw = Number(document.getElementById("prof-household-size")?.value || 0);
        const hhCount = Number.isFinite(hhRaw) && hhRaw >= 1 ? Math.round(hhRaw) : hasPartner ? 2 : 1;
        const numSeniorsNow = (p1AgeNum >= 65 ? 1 : 0) + (hasPartner && p2AgeNum >= 65 ? 1 : 0);
        const pre65Count = Math.max(0, hhCount - numSeniorsNow);
        const acaRaw = String(document.getElementById("prof-aca-premium")?.value ?? "").trim();
        const acaTotal = acaRaw === "" ? NaN : Number(acaRaw);
        if (Number.isFinite(acaTotal) && acaTotal > 0 && hhCount > 1) {
          const perPerson = acaTotal / hhCount;
          acaHintEl.textContent = `Applies during retired years before age 65 (${fmtCurrency(
            perPerson
          )}/person; mixed-age step-down bills pre-65 members = household size ${hhCount} − seniors on Medicare, now ${pre65Count}, while 400% FPL uses full household size ${hhCount}).`;
        } else if (hhCount > 1) {
          acaHintEl.textContent = `Applies during retired years before age 65 (mixed-age step-down bills pre-65 members = household size ${hhCount} − seniors on Medicare, while 400% FPL uses full household size ${hhCount}).`;
        } else {
          acaHintEl.textContent =
            "Applies only during retired years before age 65 (1-person household benchmark; shifts to Medicare at age 65).";
        }
      }
    }

    const magi2LabelEl = document.getElementById("prof-magi-2yr-label");
    if (magi2LabelEl) {
      magi2LabelEl.textContent = `${nowYr - 2} Form 1040 MAGI (for ${nowYr} Medicare IRMAA, $)`;
    }
    const magi1LabelEl = document.getElementById("prof-magi-1yr-label");
    if (magi1LabelEl) {
      magi1LabelEl.textContent = `${nowYr - 1} Form 1040 MAGI (for ${nowYr + 1} Medicare IRMAA, $)`;
    }

    const stageOverrideNum = Number(document.getElementById("prof-stage-override")?.value || 0);
    const irmaaInactive = !(
      p1AgeNum >= 63 ||
      (hasPartner && p2AgeNum >= 63) ||
      stageOverrideNum === 4
    );
    setWrapperInactiveState("prof-magi-2yr-wrap", irmaaInactive, ["prof-magi-2yr"]);
    setWrapperInactiveState("prof-magi-1yr-wrap", irmaaInactive, ["prof-magi-1yr"]);
    setHintText(
      "prof-magi-2yr-hint",
      irmaaInactive
        ? "Used starting at age 63 for 2-year Medicare IRMAA lookback"
        : `Sets ${nowYr} Medicare Part B & D IRMAA surcharges; simulated MAGI takes over automatically in ${nowYr + 2}+.`,
      true
    );
    setHintText(
      "prof-magi-1yr-hint",
      irmaaInactive
        ? "Used starting at age 63 for 2-year Medicare IRMAA lookback"
        : `Sets ${nowYr + 1} Medicare Part B & D IRMAA surcharges; simulated MAGI takes over automatically in ${nowYr + 2}+.`,
      true
    );
  }

  function populateTaxAndDeductionsFields({ p, setVal, setChk }) {
    ensureStateSelectOptions();
    setVal("prof-state", String(p.state || "CO").trim().toUpperCase());
    setVal("prof-state-tax", p.state_tax_rate ?? 4.4);
    setVal("prof-local-tax", p.local_tax_rate ?? 0);
    const futSt = String(p.future_state || "").trim().toUpperCase();
    ensureFutureStateSelectOptions(futSt);
    setVal("prof-future-state", futSt);
    setVal(
      "prof-future-state-year",
      p.future_state_year !== null && p.future_state_year !== undefined
        ? String(p.future_state_year)
        : ""
    );
    setVal(
      "prof-itemized-deduction-mode",
      p.itemized_deduction_mode === "custom_override" ? "custom_override" : "from_register"
    );
    setVal("prof-override-property-tax", p.override_property_tax_annual ?? 0);
    setVal("prof-override-mortgage-interest", p.override_mortgage_interest_annual ?? 0);
    setVal("prof-override-charitable", p.override_charitable_annual ?? 0);
    setVal("prof-override-medical", p.override_medical_annual ?? 0);
    setVal("prof-starting-property-tax", p.starting_property_tax_annual ?? 0);
    setVal("prof-starting-mortgage-interest", p.starting_mortgage_interest_annual ?? 0);
    setVal("prof-starting-charitable", p.starting_charitable_annual ?? 0);
    setVal("prof-starting-medical", p.starting_medical_annual ?? 0);
    setVal(
      "prof-asset-location-mode",
      p.asset_location_mode === "uniform" ? "uniform" : "tax_efficient"
    );
    setChk("prof-extend-salt-cap", Boolean(p.extend_salt_cap));
    setVal("prof-aca-premium", p.aca_benchmark_premium ?? 0);
    setVal("prof-magi-2yr", p.prior_2yr_magi ?? 0);
    setVal("prof-magi-1yr", p.prior_1yr_magi ?? 0);
    setVal("prof-legacy-tax", Number(((p.legacy_tax_rate ?? 0.24) * 100).toFixed(2)));
    setVal("prof-optimization-goal", p.optimization_goal || "heirs");
    setChk("prof-do-conversions", p.do_conversions !== false);
    setChk("prof-extend-senior-bonus", Boolean(p.extend_senior_bonus));
    setVal("prof-stage-override", Number(p.stage_override || 0));
    setChk("prof-enable-sepp", Boolean(p.enable_sepp));
    syncStateTaxExemptHint();
  }

  function validateAndReadTaxAndDeductionsFields({
    bounds,
    savedProfile,
    readFloatRange,
    readNonNegFloat,
    isControlInactive,
    failField,
  }) {
    const [stMin, stMax] = bounds.state_tax_rate;
    const stateTaxChk = readFloatRange(
      "prof-state-tax",
      stMin,
      stMax,
      Number(savedProfile?.state_tax_rate ?? 4.4),
      "Effective state income tax rate (%)"
    );
    if (!stateTaxChk.ok) return { ok: false, failResult: failField(stateTaxChk.el, stateTaxChk.errMsg) };

    const [locMin, locMax] = bounds.local_tax_rate;
    const localTaxChk = readFloatRange(
      "prof-local-tax",
      locMin,
      locMax,
      Number(savedProfile?.local_tax_rate ?? 0),
      "Local / city income tax rate (%)",
      { allowEmptyZero: true }
    );
    if (!localTaxChk.ok) return { ok: false, failResult: failField(localTaxChk.el, localTaxChk.errMsg) };

    const futureStateVal = String(document.getElementById("prof-future-state")?.value || "")
      .trim()
      .toUpperCase();
    const [futMin, futMax] = bounds.future_state_year;
    const futYrEl = document.getElementById("prof-future-state-year");
    const savedFutYr =
      savedProfile?.future_state_year !== null && savedProfile?.future_state_year !== undefined
        ? Number(savedProfile.future_state_year)
        : null;
    let futureStateYearVal = savedFutYr;
    if (futYrEl) {
      const rawFutYr = String(futYrEl.value ?? "").trim();
      if (rawFutYr === "") {
        futureStateYearVal = null;
      } else {
        const parsedFutYr = Number(rawFutYr);
        const futYrOk = Number.isInteger(parsedFutYr) && parsedFutYr >= futMin && parsedFutYr <= futMax;
        if (!isControlInactive(futYrEl)) {
          if (!futYrOk) {
            return {
              ok: false,
              failResult: failField(
                futYrEl,
                `Move year must be a whole number between ${futMin} and ${futMax}.`
              ),
            };
          }
          futureStateYearVal = parsedFutYr;
        } else if (futYrOk) {
          futureStateYearVal = parsedFutYr;
        }
      }
    }

    const itemModeVal =
      document.getElementById("prof-itemized-deduction-mode")?.value === "custom_override"
        ? "custom_override"
        : "from_register";
    const maxMoney = bounds.monetary_max;
    const maxMoneyFmt = maxMoney.toLocaleString("en-US");
    const saFloatSpecs = [
      ["prof-starting-property-tax", "starting_property_tax_annual", "Estimated annual property tax"],
      ["prof-starting-mortgage-interest", "starting_mortgage_interest_annual", "Estimated annual mortgage interest"],
      ["prof-starting-charitable", "starting_charitable_annual", "Estimated annual charitable giving"],
      ["prof-starting-medical", "starting_medical_annual", "Estimated annual medical expenses"],
      ["prof-override-property-tax", "override_property_tax_annual", "Custom annual property tax"],
      ["prof-override-mortgage-interest", "override_mortgage_interest_annual", "Custom annual mortgage interest"],
      ["prof-override-charitable", "override_charitable_annual", "Custom annual charitable giving"],
      ["prof-override-medical", "override_medical_annual", "Custom annual medical expenses"],
    ];
    const saVals = {};
    for (const [elId, key, label] of saFloatSpecs) {
      const chk = readNonNegFloat(
        elId,
        key,
        maxMoney,
        `${label} must be between 0 and $${maxMoneyFmt}.`
      );
      if (!chk.ok) return { ok: false, failResult: failField(chk.el, chk.errMsg) };
      saVals[key] = chk.value;
    }

    const assetLocModeVal =
      document.getElementById("prof-asset-location-mode")?.value === "uniform"
        ? "uniform"
        : "tax_efficient";
    const extSaltEl = document.getElementById("prof-extend-salt-cap");
    const extendSaltCapVal = extSaltEl
      ? Boolean(extSaltEl.checked)
      : Boolean(savedProfile?.extend_salt_cap);

    const acaChk = readFloatRange(
      "prof-aca-premium",
      0,
      bounds.aca_benchmark_premium_max,
      Number(savedProfile?.aca_benchmark_premium ?? 0),
      "Pre-65 early-retirement health benchmark",
      { allowEmptyZero: true, enforceAlways: false }
    );
    if (!acaChk.ok) return { ok: false, failResult: failField(acaChk.el, acaChk.errMsg) };

    const magi2Chk = readFloatRange(
      "prof-magi-2yr",
      0,
      bounds.prior_2yr_magi_max,
      Number(savedProfile?.prior_2yr_magi ?? 0),
      "2-year lookback Form 1040 MAGI",
      { allowEmptyZero: true, enforceAlways: false }
    );
    if (!magi2Chk.ok) return { ok: false, failResult: failField(magi2Chk.el, magi2Chk.errMsg) };

    const magi1Chk = readFloatRange(
      "prof-magi-1yr",
      0,
      bounds.prior_1yr_magi_max,
      Number(savedProfile?.prior_1yr_magi ?? 0),
      "Prior-year Form 1040 MAGI",
      { allowEmptyZero: true, enforceAlways: false }
    );
    if (!magi1Chk.ok) return { ok: false, failResult: failField(magi1Chk.el, magi1Chk.errMsg) };

    const [legMin, legMax] = bounds.legacy_tax_rate_pct;
    const legTaxEl = document.getElementById("prof-legacy-tax");
    let legacyTaxDecimal = Number(savedProfile?.legacy_tax_rate ?? 0.24);
    if (legTaxEl) {
      const rawLegTax = String(legTaxEl.value ?? "").trim();
      const parsedLegTax = rawLegTax === "" ? NaN : Number(rawLegTax);
      if (!Number.isFinite(parsedLegTax) || parsedLegTax < legMin || parsedLegTax > legMax) {
        return {
          ok: false,
          failResult: failField(
            legTaxEl,
            `Heir tax rate on pre-tax accounts must be between ${legMin}% and ${legMax}%.`
          ),
        };
      }
      legacyTaxDecimal = parsedLegTax / 100;
    }

    const doConvEl = document.getElementById("prof-do-conversions");
    const doConversionsVal = doConvEl ? Boolean(doConvEl.checked) : savedProfile?.do_conversions !== false;
    const extSeniorEl = document.getElementById("prof-extend-senior-bonus");
    const extendSeniorVal = extSeniorEl ? Boolean(extSeniorEl.checked) : Boolean(savedProfile?.extend_senior_bonus);

    return {
      ok: true,
      fields: {
        state: String(document.getElementById("prof-state")?.value || "CO").trim().toUpperCase(),
        state_tax_rate: stateTaxChk.value,
        local_tax_rate: localTaxChk.value,
        future_state: futureStateVal,
        future_state_year: futureStateYearVal,
        extend_salt_cap: extendSaltCapVal,
        asset_location_mode: assetLocModeVal,
        itemized_deduction_mode: itemModeVal,
        aca_benchmark_premium: acaChk.value,
        prior_2yr_magi: magi2Chk.value,
        prior_1yr_magi: magi1Chk.value,
        legacy_tax_rate: legacyTaxDecimal,
        optimization_goal:
          document.getElementById("prof-optimization-goal")?.value ||
          savedProfile?.optimization_goal ||
          "heirs",
        do_conversions: doConversionsVal,
        extend_senior_bonus: extendSeniorVal,
        stage_override: Number(document.getElementById("prof-stage-override")?.value || 0),
        enable_sepp: Boolean(document.getElementById("prof-enable-sepp")?.checked),
        ...saVals,
      },
    };
  }

  function syncSettingsLiveDerivedPanels(state) {
    if (!state) return;
    const settingsTaxAssumptionsContent = document.getElementById(
      "settings-tax-assumptions-content"
    );
    if (settingsTaxAssumptionsContent && state.tax_assumptions) {
      settingsTaxAssumptionsContent.innerHTML = renderTaxAssumptionsBody(
        state.tax_assumptions,
        state.plan_assumptions
      );
    }
  }

  Object.assign(ST, {
    getStateRatesMap,
    getRetirementExemptStatesSet,
    ensureStateSelectOptions,
    ensureFutureStateSelectOptions,
    ensureUserTimezoneSelectOptions,
    syncStateTaxExemptHint,
    syncTaxHealthcareAndDeductionsDynamicState,
    populateTaxAndDeductionsFields,
    validateAndReadTaxAndDeductionsFields,
    syncSettingsLiveDerivedPanels,
  });
})();
