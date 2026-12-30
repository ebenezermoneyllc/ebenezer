/**
 * Ebenezer Money Settings Tab (`tab_settings.js`)
 *
 * Registers `"settings"` on `window.WC`, renders `sync_and_polling_status`, and
 * wires `#settings-extras` controls:
 *   - Silent auto-save on `#profile-form` `change` / `focusout` / `Enter` (`< 2ms`
 *     serialized `PATCH /api/profile` with `expected_version` optimistic concurrency)
 *   - Single deferred `GET /api/dashboard` recalculation when leaving `Settings`
 *   - Conditional field wrappers, live `#prof-swr-hint`, `tracked_market_tickers`,
 *     polling intervals, backup/import/demo actions, and unified category rules.
 *
 * Zero raw hex or hardcoded rgba literals.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before tab_settings.js");
  }
  const ST = WC.settings;
  if (!ST) {
    throw new Error("settings/settings_tax_and_deductions.js must load before tab_settings.js");
  }

  const { currency: fmtCurrency, escapeHtml, triggerJsonDownload } = WC.fmt;
  const {
    withGlobalBusy,
    confirmDestructiveAction,
    openAppDialog,
    closeFormDialog,
    showFormError,
    showNotice,
    runUiAsync,
    renderUnifiedCategoryRowsHtml,
    bindCategoryTableRowActions,
    handleAddCategoryFormSubmit,
    openCategoryConsolidateDialog,
    switchActiveDatafileBySlug,
    openSamplePickerDialog,
  } = WC.ui;
  const {
    getStateRatesMap,
    ensureUserTimezoneSelectOptions,
    syncStateTaxExemptHint,
    syncTaxHealthcareAndDeductionsDynamicState,
    populateTaxAndDeductionsFields,
    validateAndReadTaxAndDeductionsFields,
    syncSettingsLiveDerivedPanels,
  } = ST;
  const { computeAgeFromBirthYear } = WC.domain;

  let HAS_UNCOMMITTED_INPUT = false;
  let PENDING_SETTINGS_RECALC = false;
  let LOADED_PROFILE_VERSION = null;
  let LAST_SAVED_PAYLOAD_JSON = "";
  let PROFILE_PATCH_CHAIN = Promise.resolve();
  let IN_FLIGHT_PATCH_COUNT = 0;
  let ACTIVE_TREND_CATEGORY = "stock-etfs";
  let DRAFT_TREND_OVERRIDES = {};
  let PENDING_WHATIF_SAVE_HANDLER = null;

  function getProfileBounds() {
    const B = WC.bounds;
    return {
      swr_target_pct: B.range("swr_target_pct"),
      household_size: B.range("household_size"),
      state_tax_rate: B.range("state_tax_rate"),
      local_tax_rate: B.range("local_tax_rate"),
      future_state_year: B.range("future_state_year"),
      ss_claim_age: B.range("ss_claim_age"),
      pension_start_age: B.range("pension_start_age"),
      pension_end_age: B.range("pension_end_age"),
      retirement_age: B.range("retirement_age"),
      plan_end_age: B.range("plan_end_age"),
      legacy_tax_rate_pct: B.range("legacy_tax_rate_pct"),
      inflation_rate_pct: B.range("inflation_rate_pct"),
      swr_adjustment: B.range("swr_adjustment"),
      change_cap: B.range("change_cap"),
      withdrawal_floor: B.range("withdrawal_floor"),
      mc_runs: B.range("mc_runs"),
      slippage_rate_pct: B.range("slippage_rate_pct"),
      trend_window: B.range("trend_window"),
      stop_loss: B.range("stop_loss"),
      mma_band_weight: B.range("mma_band_weight"),
      joint_paycheck_p1_share_pct: B.range("joint_paycheck_p1_share_pct"),
      age_offset_bounds: B.range("age_offset_bounds"),
      monetary_max: B.max("monetary_max"),
      contrib_max: B.max("contrib_max"),
      planned_retirement_spend_max: B.max("planned_retirement_spend_max"),
      starting_net_pay_annual_max: B.max("starting_net_pay_annual_max"),
      starting_spending_annual_max: B.max("starting_spending_annual_max"),
      starting_trad_contrib_annual_max: B.max("starting_trad_contrib_annual_max"),
      starting_roth_hsa_contrib_annual_max: B.max("starting_roth_hsa_contrib_annual_max"),
      ss_annual_fra_max: B.max("ss_annual_fra_max"),
      spouse_ss_annual_fra_max: B.max("spouse_ss_annual_fra_max"),
      pension_annual_max: B.max("pension_annual_max"),
      spouse_pension_annual_max: B.max("spouse_pension_annual_max"),
      aca_benchmark_premium_max: B.max("aca_benchmark_premium_max"),
      prior_2yr_magi_max: B.max("prior_2yr_magi_max"),
      prior_1yr_magi_max: B.max("prior_1yr_magi_max"),
      name_max_len: B.maxLen("name_max_len"),
      user_timezone_max_len: B.maxLen("user_timezone_max_len"),
      ticker_max_len: B.maxLen("ticker_max_len"),
      tracked_tickers_max_len: B.maxLen("tracked_tickers_max_len"),
    };
  }

  function getDefaultStrategiesMap() {
    const rtDefs = WC.defaults ? WC.defaults() : {};
    return rtDefs?.default_investing_strategies || {};
  }

  function getEffectiveCategoryStrategy(catKey) {
    const defs = getDefaultStrategiesMap();
    const baseCat = defs[catKey] || defs["stock-etfs"] || {};
    const ovrCat = DRAFT_TREND_OVERRIDES[catKey] || {};
    const pick = (stratKey, shortAlias) => {
      const ovrVal = ovrCat[stratKey] || ovrCat[shortAlias];
      const src = Array.isArray(ovrVal)
        ? ovrVal
        : ovrVal && typeof ovrVal === "object"
        ? [ovrVal]
        : baseCat[stratKey] || [];
      return src.map((b) => ({ ...b }));
    };
    return {
      STRATEGY_MA: pick("STRATEGY_MA", "MA"),
      STRATEGY_EXCESS_RETURN_SMA: pick("STRATEGY_EXCESS_RETURN_SMA", "SMA"),
      STRATEGY_EXCESS_RETURN_MMA: pick("STRATEGY_EXCESS_RETURN_MMA", "MMA"),
    };
  }

  function formatStopHint(stopVal) {
    const [stopMin, stopMax] = getProfileBounds().stop_loss;
    const n = Number(stopVal);
    if (!Number.isFinite(n) || n < stopMin || n > stopMax) {
      return `Enter retention between ${stopMin.toFixed(2)} and ${stopMax.toFixed(2)}`;
    }
    const dropPct = Math.max(0, (1 - n) * 100);
    return dropPct < 0.05
      ? "No trailing stop exit (1.00)"
      : `${dropPct.toFixed(1)}% trailing stop from peak`;
  }

  function syncTrendControlsVisualHints() {
    const [mmaMin, mmaMax] = getProfileBounds().mma_band_weight;
    const maStopHint = document.getElementById("trend-ma-stop-hint");
    if (maStopHint) {
      maStopHint.textContent = formatStopHint(document.getElementById("trend-ma-stop")?.value);
    }
    const smaStopHint = document.getElementById("trend-sma-stop-hint");
    if (smaStopHint) {
      smaStopHint.textContent = formatStopHint(document.getElementById("trend-sma-stop")?.value);
    }
    ["1", "2", "3"].forEach((bandIdx) => {
      const bandHint = document.getElementById(`trend-mma-b${bandIdx}-stop-hint`);
      if (bandHint) {
        bandHint.textContent = formatStopHint(
          document.getElementById(`trend-mma-b${bandIdx}-stop`)?.value
        );
      }
    });
    const wBadge = document.getElementById("trend-mma-weight-badge");
    if (wBadge) {
      const w1 = Number(document.getElementById("trend-mma-b1-weight")?.value || 0);
      const w2 = Number(document.getElementById("trend-mma-b2-weight")?.value || 0);
      const w3 = Number(document.getElementById("trend-mma-b3-weight")?.value || 0);
      const wSum = w1 + w2 + w3;
      const ok =
        Number.isFinite(wSum) &&
        Math.abs(wSum - 100) <= 0.25 &&
        w1 >= mmaMin &&
        w1 <= mmaMax &&
        w2 >= mmaMin &&
        w2 <= mmaMax &&
        w3 >= mmaMin &&
        w3 <= mmaMax;
      wBadge.textContent = `Band weights: ${Number.isFinite(wSum) ? wSum.toFixed(1) : "—"}%${
        ok ? "" : " (must sum to 100%)"
      }`;
      wBadge.className = ok ? "badge-green" : "badge-amber";
    }
  }

  function populateTrendCategoryInputs(catKey) {
    const cleanCat = String(catKey || "stock-etfs");
    ACTIVE_TREND_CATEGORY = cleanCat;
    const sel = document.getElementById("trend-override-category-select");
    if (sel) sel.value = cleanCat;
    const eff = getEffectiveCategoryStrategy(cleanCat);
    const ma0 = eff.STRATEGY_MA[0] || { ma_short: 50, ma_long: 200, stop_loss: 0.85 };
    const sma0 = eff.STRATEGY_EXCESS_RETURN_SMA[0] || { ma_short: 250, ma_long: 250, stop_loss: 0.85 };
    const mma = eff.STRATEGY_EXCESS_RETURN_MMA || [];
    const b1 = mma[0] || { ma_short: 63, ma_long: 120, stop_loss: 0.87, percent_of_portfolio: 33.33 };
    const b2 = mma[1] || { ma_short: 120, ma_long: 120, stop_loss: 0.87, percent_of_portfolio: 33.33 };
    const b3 = mma[2] || { ma_short: 250, ma_long: 120, stop_loss: 0.84, percent_of_portfolio: 33.34 };

    const setInput = (id, v) => {
      const el = document.getElementById(id);
      if (el) {
        el.value = String(v);
        syncFieldAriaInvalid(el, false);
      }
    };

    setInput("trend-ma-short", ma0.ma_short);
    setInput("trend-ma-long", ma0.ma_long);
    setInput("trend-ma-stop", Number(Number(ma0.stop_loss).toFixed(4)));

    setInput("trend-sma-short", sma0.ma_short);
    setInput("trend-sma-long", sma0.ma_long);
    setInput("trend-sma-stop", Number(Number(sma0.stop_loss).toFixed(4)));

    setInput("trend-mma-rf-long", b1.ma_long ?? 120);
    setInput("trend-mma-b1-short", b1.ma_short);
    setInput("trend-mma-b1-stop", Number(Number(b1.stop_loss).toFixed(4)));
    setInput("trend-mma-b1-weight", Number(Number(b1.percent_of_portfolio).toFixed(2)));
    setInput("trend-mma-b2-short", b2.ma_short);
    setInput("trend-mma-b2-stop", Number(Number(b2.stop_loss).toFixed(4)));
    setInput("trend-mma-b2-weight", Number(Number(b2.percent_of_portfolio).toFixed(2)));
    setInput("trend-mma-b3-short", b3.ma_short);
    setInput("trend-mma-b3-stop", Number(Number(b3.stop_loss).toFixed(4)));
    setInput("trend-mma-b3-weight", Number(Number(b3.percent_of_portfolio).toFixed(2)));

    syncTrendControlsVisualHints();
  }

  function validateAndSyncActiveTrendCategoryIntoDraft(failField) {
    const catKey = ACTIVE_TREND_CATEGORY || "stock-etfs";
    const defs = getDefaultStrategiesMap();
    const baseCat = defs[catKey] || defs["stock-etfs"] || {};
    if (!document.getElementById("trend-ma-short")) {
      return { valid: true };
    }
    const bounds = getProfileBounds();
    const [winMin, winMax] = bounds.trend_window;
    const [stopMin, stopMax] = bounds.stop_loss;
    const [mmaMin, mmaMax] = bounds.mma_band_weight;

    const readIntWin = (id, label) => {
      const el = document.getElementById(id);
      const raw = String(el?.value ?? "").trim();
      const num = raw === "" ? NaN : Number(raw);
      if (!Number.isInteger(num) || num < winMin || num > winMax) {
        return {
          error: failField(
            el,
            `${label} must be a whole number between ${winMin} and ${winMax} days.`
          ),
        };
      }
      return { value: num, el };
    };

    const readStop = (id, label) => {
      const el = document.getElementById(id);
      const raw = String(el?.value ?? "").trim();
      const num = raw === "" ? NaN : Number(raw);
      if (!Number.isFinite(num) || num < stopMin || num > stopMax) {
        return {
          error: failField(
            el,
            `${label} must be between ${stopMin.toFixed(2)} and ${stopMax.toFixed(2)}.`
          ),
        };
      }
      return { value: Number(num.toFixed(4)), el };
    };

    const maS = readIntWin("trend-ma-short", "MA fast window");
    if (maS.error) return maS.error;
    const maL = readIntWin("trend-ma-long", "MA slow window");
    if (maL.error) return maL.error;
    if (maS.value >= maL.value) {
      return failField(
        maS.el,
        `MA fast window (${maS.value}d) must be shorter than MA slow window (${maL.value}d).`
      );
    }
    const maStop = readStop("trend-ma-stop", "MA stop retention");
    if (maStop.error) return maStop.error;

    const smaS = readIntWin("trend-sma-short", "SMA asset return window");
    if (smaS.error) return smaS.error;
    const smaL = readIntWin("trend-sma-long", "SMA T-bill yield window");
    if (smaL.error) return smaL.error;
    const smaStop = readStop("trend-sma-stop", "SMA stop retention");
    if (smaStop.error) return smaStop.error;

    const mmaRf = readIntWin("trend-mma-rf-long", "MMA T-bill yield window");
    if (mmaRf.error) return mmaRf.error;

    const b1S = readIntWin("trend-mma-b1-short", "MMA Band 1 window");
    if (b1S.error) return b1S.error;
    const b1Stop = readStop("trend-mma-b1-stop", "MMA Band 1 stop retention");
    if (b1Stop.error) return b1Stop.error;

    const b2S = readIntWin("trend-mma-b2-short", "MMA Band 2 window");
    if (b2S.error) return b2S.error;
    const b2Stop = readStop("trend-mma-b2-stop", "MMA Band 2 stop retention");
    if (b2Stop.error) return b2Stop.error;

    const b3S = readIntWin("trend-mma-b3-short", "MMA Band 3 window");
    if (b3S.error) return b3S.error;
    const b3Stop = readStop("trend-mma-b3-stop", "MMA Band 3 stop retention");
    if (b3Stop.error) return b3Stop.error;

    const w1El = document.getElementById("trend-mma-b1-weight");
    const w2El = document.getElementById("trend-mma-b2-weight");
    const w3El = document.getElementById("trend-mma-b3-weight");
    const w1 = String(w1El?.value ?? "").trim() === "" ? NaN : Number(w1El.value);
    const w2 = String(w2El?.value ?? "").trim() === "" ? NaN : Number(w2El.value);
    const w3 = String(w3El?.value ?? "").trim() === "" ? NaN : Number(w3El.value);
    if (!Number.isFinite(w1) || w1 < mmaMin || w1 > mmaMax) {
      return failField(w1El, `MMA Band 1 weight must be between ${mmaMin}% and ${mmaMax}%.`);
    }
    if (!Number.isFinite(w2) || w2 < mmaMin || w2 > mmaMax) {
      return failField(w2El, `MMA Band 2 weight must be between ${mmaMin}% and ${mmaMax}%.`);
    }
    if (!Number.isFinite(w3) || w3 < mmaMin || w3 > mmaMax) {
      return failField(w3El, `MMA Band 3 weight must be between ${mmaMin}% and ${mmaMax}%.`);
    }
    const wSum = w1 + w2 + w3;
    if (Math.abs(wSum - 100) > 0.25) {
      return failField(
        w1El,
        `MMA band weights must sum to 100% (currently ${wSum.toFixed(2)}%).`
      );
    }

    const defMa = (baseCat.STRATEGY_MA || [])[0] || { ma_short: 50, ma_long: 200, stop_loss: 0.85 };
    const defSma = (baseCat.STRATEGY_EXCESS_RETURN_SMA || [])[0] || {
      ma_short: 250,
      ma_long: 250,
      stop_loss: 0.85,
    };
    const defMma = baseCat.STRATEGY_EXCESS_RETURN_MMA || [];

    const nextCatOvr = {};
    if (
      maS.value !== Number(defMa.ma_short) ||
      maL.value !== Number(defMa.ma_long) ||
      Math.abs(maStop.value - Number(defMa.stop_loss)) > 1e-4
    ) {
      nextCatOvr.STRATEGY_MA = [
        {
          ma_short: maS.value,
          ma_long: maL.value,
          stop_loss: maStop.value,
          percent_of_portfolio: 100.0,
        },
      ];
    }

    if (
      smaS.value !== Number(defSma.ma_short) ||
      smaL.value !== Number(defSma.ma_long) ||
      Math.abs(smaStop.value - Number(defSma.stop_loss)) > 1e-4
    ) {
      nextCatOvr.STRATEGY_EXCESS_RETURN_SMA = [
        {
          ma_short: smaS.value,
          ma_long: smaL.value,
          stop_loss: smaStop.value,
          percent_of_portfolio: 100.0,
        },
      ];
    }

    const normW1 = (w1 / wSum) * 100;
    const normW2 = (w2 / wSum) * 100;
    const normW3 = (w3 / wSum) * 100;
    const candMma = [
      { ma_short: b1S.value, ma_long: mmaRf.value, stop_loss: b1Stop.value, percent_of_portfolio: normW1 },
      { ma_short: b2S.value, ma_long: mmaRf.value, stop_loss: b2Stop.value, percent_of_portfolio: normW2 },
      { ma_short: b3S.value, ma_long: mmaRf.value, stop_loss: b3Stop.value, percent_of_portfolio: normW3 },
    ];
    const mmaDiffers =
      defMma.length !== 3 ||
      candMma.some((b, idx) => {
        const db = defMma[idx] || {};
        return (
          b.ma_short !== Number(db.ma_short) ||
          b.ma_long !== Number(db.ma_long) ||
          Math.abs(b.stop_loss - Number(db.stop_loss)) > 1e-4 ||
          Math.abs(b.percent_of_portfolio - Number(db.percent_of_portfolio)) > 0.05
        );
      });
    if (mmaDiffers) {
      nextCatOvr.STRATEGY_EXCESS_RETURN_MMA = candMma;
    }

    if (Object.keys(nextCatOvr).length > 0) {
      DRAFT_TREND_OVERRIDES[catKey] = nextCatOvr;
    } else {
      delete DRAFT_TREND_OVERRIDES[catKey];
    }
    return { valid: true };
  }

  function setProfileSaveBadge(mode, text) {
    const badge = document.getElementById("profile-save-status");
    if (!badge) return;
    if (WC.isStaticDemo?.()) {
      badge.className = "badge-muted";
      badge.textContent = "Read-only in demo";
      return;
    }
    if (mode === "saved") {
      badge.className = "badge-green";
      badge.textContent =
        PENDING_SETTINGS_RECALC && (!text || text === "Saved")
          ? "Saved · Projections update when you leave Settings"
          : text || "Saved";
    } else if (mode === "error") {
      badge.className = "badge-amber";
      badge.textContent = text || "Check highlighted field";
    } else {
      badge.className = "badge-muted";
      badge.textContent = text || "Saved automatically";
    }
  }

  function applyStaticDemoSettingsLock() {
    if (!WC.isStaticDemo?.()) return;

    const profCard = document.getElementById("profile-settings-card");
    if (profCard) {
      const headerEl = Array.from(profCard.children || []).find(
        (ch) => String(ch.tagName || "").toUpperCase() === "HEADER"
      );
      const headerHint = headerEl ? headerEl.querySelector("p.field-hint") : null;
      if (headerHint) {
        headerHint.textContent =
          "Two-person birth years, work status, Social Security, pensions, tax filing details, and stage view. Read-only in the static browser showcase.";
      }
      setProfileSaveBadge("muted", "Read-only in demo");

      let banner = document.getElementById("settings-static-demo-banner");
      if (!banner) {
        const bannerBodyHtml =
          "<strong>Read-only in static demo:</strong> Profile, category, schedule, and network controls are locked here. You can still switch <strong>Projections display dollars</strong> below, change the <strong>Active data file</strong> to explore all 6 scenarios, and export JSON or CSV backups.";
        if (headerEl && typeof headerEl.insertAdjacentElement === "function") {
          banner = Object.assign(document.createElement("div"), {
            id: "settings-static-demo-banner",
            className: "cashflow-provenance-banner",
            innerHTML: bannerBodyHtml,
          });
          banner.setAttribute("role", "status");
          headerEl.insertAdjacentElement("afterend", banner);
        } else if (typeof profCard.insertAdjacentHTML === "function") {
          profCard.insertAdjacentHTML("afterbegin", `<div id="settings-static-demo-banner" class="cashflow-provenance-banner" role="status">${bannerBodyHtml}</div>`);
        }
      }
    }

    const ALLOWLISTED_IDS = new Set(["prof-dollars-mode", "settings-datafile-select", "btn-export-backup-json"]);
    const lockContainerControls = (rootEl) => {
      if (!rootEl) return;
      rootEl.querySelectorAll("input, select, textarea, button").forEach((ctrl) => {
        if (ALLOWLISTED_IDS.has(ctrl.id)) {
          ctrl.disabled = false;
          ctrl.closest(".form-field, .checkbox-row")?.classList.remove("is-mode-inactive");
        } else if (ctrl.classList.contains("info-popover-btn")) {
          ctrl.disabled = false;
        } else {
          ctrl.disabled = true;
          ctrl.closest(".form-field, .checkbox-row, .guardrails-fields-wrap, .eb-network-field")?.classList.add("is-mode-inactive");
        }
      });
    };

    lockContainerControls(profCard);
    lockContainerControls(document.getElementById("spending-categories-settings-card"));
    lockContainerControls(document.getElementById("external-sources-settings-card"));
    const refreshBtn = document.getElementById("btn-refresh-now");
    if (refreshBtn) refreshBtn.disabled = true;
  }

  function clearProfileErrorBanner() {
    const profErrorBox = document.getElementById("profile-form-error");
    if (profErrorBox) {
      profErrorBox.hidden = true;
      profErrorBox.textContent = "";
    }
  }

  function showProfileErrorBanner(msg) {
    const profErrorBox = document.getElementById("profile-form-error");
    if (profErrorBox) {
      profErrorBox.textContent = msg;
      profErrorBox.hidden = false;
    } else {
      showNotice(msg, true);
    }
    setProfileSaveBadge("error", "Check highlighted field");
  }

  function syncFieldAriaInvalid(el, isInvalid) {
    if (!el || typeof el.setAttribute !== "function") return;
    el.setAttribute("aria-invalid", isInvalid ? "true" : "false");
  }

  let MANUAL_STARTING_ESTIMATES_OPEN = null;
  let LAST_STARTING_ESTIMATES_SLUG = null;
  let LAST_LIVE_BOOTSTRAP_ELIGIBLE = null;
  let PENDING_PROGRAMMATIC_ACCORDION_OPEN = null;

  function setWrapperInactiveState(wrapEl, isInactive, controls = []) {
    const w = typeof wrapEl === "string" ? document.getElementById(wrapEl) : wrapEl;
    if (w) {
      w.hidden = false;
      w.classList.toggle("is-mode-inactive", Boolean(isInactive));
    }
    for (const c of controls) {
      const ctrl = typeof c === "string" ? document.getElementById(c) : c;
      if (ctrl) {
        ctrl.disabled = Boolean(isInactive);
        if (isInactive) syncFieldAriaInvalid(ctrl, false);
      }
    }
  }

  function setHintText(idOrEl, text, visible = true) {
    const el = typeof idOrEl === "string" ? document.getElementById(idOrEl) : idOrEl;
    if (!el) return;
    el.textContent = text;
    el.hidden = !visible;
  }

  function setStartingEstimatesAccordionOpenProgrammatically(isOpen) {
    const accEl = document.getElementById("starting-estimates-accordion");
    const want = Boolean(isOpen);
    if (accEl) {
      accEl.hidden = false;
      if (Boolean(accEl.open) !== want) {
        PENDING_PROGRAMMATIC_ACCORDION_OPEN = want;
        accEl.open = want;
        setTimeout(() => {
          if (PENDING_PROGRAMMATIC_ACCORDION_OPEN === want) {
            PENDING_PROGRAMMATIC_ACCORDION_OPEN = null;
          }
        }, 0);
      }
    }
  }

  function resolveActiveFormTimezone() {
    const selVal = String(document.getElementById("prof-user-timezone")?.value ?? "").trim();
    if (selVal) return selVal;
    const p = WC.state.payload?.user_profile || {};
    if (p.profile_configured === false) {
      return WC.fmt.detectBrowserTimezone();
    }
    return String(
      p.user_timezone ||
        (WC.defaults ? WC.defaults()?.default_user_timezone : "") ||
        "America/New_York"
    ).trim();
  }

  function syncProfileFormDynamicState() {
    const activeTz = resolveActiveFormTimezone();
    const nowYr = Number(WC.fmt.todayIsoLocal(activeTz).slice(0, 4));
    const [minBirthYear, maxBirthYear] = WC.bounds.birthYearRange(nowYr);
    ["prof-birth-year", "prof-spouse-birth-year"].forEach((byId) => {
      const byInp = document.getElementById(byId);
      if (byInp) {
        byInp.setAttribute("min", String(minBirthYear));
        byInp.setAttribute("max", String(maxBirthYear));
      }
    });
    const filingStatus = String(
      document.getElementById("prof-filing-status")?.value || "married_filing_jointly"
    )
      .trim()
      .toLowerCase();
    const hasPartnerChk = document.getElementById("prof-has-partner");
    const p2Grid = document.getElementById("person-2-fields-grid");
    const hasPartner = WC.isJointPartnerActive(
      filingStatus,
      Boolean(hasPartnerChk && hasPartnerChk.checked)
    );
    if (p2Grid) {
      p2Grid.hidden = !hasPartner;
    }
    const fsHintEl = document.getElementById("prof-filing-status-hint");
    if (fsHintEl) {
      if (filingStatus === "married_filing_separately") {
        fsHintEl.textContent =
          "Models 1 filer under Married Filing Separately rules ($16,100 standard deduction, $0 Senior Bonus, $0 ACA subsidy, $125k NIIT, 85% Social Security taxation from $0, and higher Medicare IRMAA brackets above $109k). You can model a spouse's separate MFS return in a second data file in the top App Bar.";
        fsHintEl.hidden = false;
      } else {
        fsHintEl.textContent = "";
        fsHintEl.hidden = true;
      }
    }

    const p1ByRaw = document.getElementById("prof-birth-year")?.value ?? "";
    const p1AgeVal = computeAgeFromBirthYear(p1ByRaw, activeTz);
    const p1AgeHint = document.getElementById("prof-p1-age-hint");
    if (p1AgeHint) {
      p1AgeHint.textContent = p1AgeVal !== null ? `Age ${p1AgeVal}` : "Enter 4-digit birth year";
    }

    const p2ByRaw = document.getElementById("prof-spouse-birth-year")?.value ?? "";
    const p2AgeVal = computeAgeFromBirthYear(p2ByRaw, activeTz);
    const p2AgeHint = document.getElementById("prof-p2-age-hint");
    if (p2AgeHint) {
      p2AgeHint.textContent = p2AgeVal !== null ? `Age ${p2AgeVal}` : "Enter 4-digit birth year";
    }

    const p1Ret = document.getElementById("prof-is-retired")?.value === "true";
    const p2Ret = document.getElementById("prof-spouse-is-retired")?.value === "true";
    const hhAllRetired = p1Ret && (!hasPartner || p2Ret);
    const modeSel = document.getElementById("prof-retirement-planning-mode");
    const rawPlanMode = String(modeSel?.value || "fixed_both")
      .trim()
      .toLowerCase();
    if (modeSel) {
      const optAge = modeSel.querySelector('option[value="solve_age"]');
      const optSpend = modeSel.querySelector('option[value="solve_spend"]');
      const optFixed = modeSel.querySelector('option[value="fixed_both"]');
      if (optAge) {
        optAge.hidden = false;
        optAge.disabled = hhAllRetired;
        optAge.textContent = "Target spend → solve age";
      }
      if (optSpend) {
        optSpend.hidden = false;
        optSpend.disabled = false;
        optSpend.textContent = "Target age → solve spend";
      }
      if (optFixed) {
        optFixed.hidden = false;
        optFixed.disabled = false;
        optFixed.textContent = "Enter both age & spend";
      }
    }
    let activePlanMode = ["fixed_both", "solve_age", "solve_spend"].includes(rawPlanMode)
      ? rawPlanMode
      : "fixed_both";
    if (hhAllRetired && activePlanMode === "solve_age") {
      activePlanMode = "fixed_both";
      if (modeSel) modeSel.value = "fixed_both";
    }
    const planModeWrap = document.getElementById("prof-retirement-planning-mode-wrap");
    if (planModeWrap) {
      planModeWrap.hidden = false;
    }

    const cf = WC.state.payload?.widgets?.cash_flow_run_rate || {};
    const solvedPlan =
      WC.state.payload?.solved_retirement_plan ||
      WC.state.payload?.widgets?.lifecycle_telemetry?.solved_retirement_plan ||
      null;
    const canUseSolvedTelemetry = Boolean(
      solvedPlan &&
        solvedPlan.active &&
        solvedPlan.mode === activePlanMode &&
        !PENDING_SETTINGS_RECALC &&
        !HAS_UNCOMMITTED_INPUT &&
        IN_FLIGHT_PATCH_COUNT === 0
    );

    const p1RetAgeInp = document.getElementById("prof-ret-age");
    setWrapperInactiveState("prof-ret-age-wrap", p1Ret || activePlanMode === "solve_age", [p1RetAgeInp]);
    const p1RetAgeRaw = Number(p1RetAgeInp?.value);
    if (p1Ret) {
      setHintText("prof-ret-age-hint", "Inactive while Work status is Retired", true);
    } else if (activePlanMode === "solve_age") {
      setHintText(
        "prof-ret-age-hint",
        canUseSolvedTelemetry
          ? `Solved from spending target: Age ${solvedPlan.solved_retirement_age} (${solvedPlan.solved_retirement_year})`
          : "Solved from spending target when projections update",
        true
      );
    } else if (p1AgeVal !== null && Number.isFinite(p1RetAgeRaw) && p1RetAgeRaw <= p1AgeVal) {
      const effRet1 = Math.max(p1AgeVal + 1, Math.round(p1RetAgeRaw));
      setHintText(
        "prof-ret-age-hint",
        `Already age ${p1AgeVal} while Working — projections model retirement at age ${effRet1}. Update planned retirement age or switch Work status to Retired.`,
        true
      );
    } else {
      setHintText("prof-ret-age-hint", "", false);
    }

    const p1PenInactive = !(Number(document.getElementById("prof-pension")?.value || 0) > 0);
    setWrapperInactiveState("prof-p1-pension-start-wrap", p1PenInactive, [
      "prof-pension-start",
      "prof-pension-cola",
    ]);
    setWrapperInactiveState("prof-p1-pension-end-wrap", p1PenInactive, ["prof-pension-end"]);
    setHintText(
      "prof-p1-pension-end-hint",
      p1PenInactive
        ? "Inactive — enter an annual pension above $0/yr to set pension ages and COLA."
        : "",
      p1PenInactive
    );

    const p2RetAgeInp = document.getElementById("prof-spouse-ret-age");
    setWrapperInactiveState("prof-spouse-ret-age-wrap", p2Ret || activePlanMode === "solve_age", [
      p2RetAgeInp,
    ]);
    const p2RetAgeRaw = Number(p2RetAgeInp?.value);
    if (p2Ret) {
      setHintText("prof-spouse-ret-age-hint", "Inactive while Work status is Retired", true);
    } else if (activePlanMode === "solve_age") {
      const solvedSpAge =
        solvedPlan?.solved_spouse_retirement_age ?? solvedPlan?.solved_retirement_age;
      setHintText(
        "prof-spouse-ret-age-hint",
        canUseSolvedTelemetry
          ? `Solved from spending target: Age ${solvedSpAge} (${solvedPlan.solved_retirement_year})`
          : "Solved from spending target when projections update",
        true
      );
    } else if (
      hasPartner &&
      p2AgeVal !== null &&
      Number.isFinite(p2RetAgeRaw) &&
      p2RetAgeRaw <= p2AgeVal
    ) {
      const effRet2 = Math.max(p2AgeVal + 1, Math.round(p2RetAgeRaw));
      setHintText(
        "prof-spouse-ret-age-hint",
        `Already age ${p2AgeVal} while Working — projections model retirement at age ${effRet2}. Update retirement age or switch Work status to Retired.`,
        true
      );
    } else {
      setHintText("prof-spouse-ret-age-hint", "", false);
    }

    const p1AgeNum = p1AgeVal ?? 48;
    const p2AgeNum = hasPartner ? (p2AgeVal ?? p1AgeNum) : 99;
    const p1EffRetAge = p1Ret
      ? p1AgeNum
      : Math.max(p1AgeNum + 1, Number.isFinite(p1RetAgeRaw) ? Math.round(p1RetAgeRaw) : p1AgeNum + 1);
    const p2EffRetAge = p2Ret
      ? p2AgeNum
      : Math.max(p2AgeNum + 1, Number.isFinite(p2RetAgeRaw) ? Math.round(p2RetAgeRaw) : p2AgeNum + 1);
    const p1EffRetYear = nowYr + (p1EffRetAge - p1AgeNum);
    const p2EffRetYear = nowYr + (p2EffRetAge - p2AgeNum);
    const regEarnedJoint12m = Number(cf.reg_earned_joint_12m || 0);
    const jointPayActive = Boolean(
      hasPartner && !p1Ret && !p2Ret && p1EffRetYear !== p2EffRetYear && regEarnedJoint12m > 0
    );
    setWrapperInactiveState("prof-joint-pay-share-wrap", !jointPayActive, ["prof-joint-pay-share"]);
    setHintText(
      "prof-joint-pay-share-hint",
      jointPayActive
        ? "Splits joint-account paychecks when one partner retires earlier than the other."
        : p1Ret || p2Ret
        ? "Inactive — one or both partners are already retired (activates when both are working with staggered retirement years and joint paycheck deposits)."
        : p1EffRetYear === p2EffRetYear
        ? "Inactive — both partners share the same planned retirement year (activates when one partner retires earlier with joint paycheck deposits)."
        : "Inactive — no trailing 12-month joint-account paycheck deposits recorded (activates when joint paychecks exist and partners retire in different years).",
      true
    );

    const p2PenInactive = !(Number(document.getElementById("prof-spouse-pension")?.value || 0) > 0);
    setWrapperInactiveState("prof-p2-pension-start-wrap", p2PenInactive, [
      "prof-spouse-pension-start",
      "prof-spouse-pension-cola",
    ]);
    setWrapperInactiveState("prof-p2-pension-end-wrap", p2PenInactive, ["prof-spouse-pension-end"]);
    setHintText(
      "prof-p2-pension-end-hint",
      p2PenInactive
        ? "Inactive — enter a second person pension above $0/yr to set pension ages and COLA."
        : "",
      p2PenInactive
    );

    syncStateTaxExemptHint();

    const retSpendMode =
      document.getElementById("prof-retirement-spend-mode")?.value === "planned_budget"
        ? "planned_budget"
        : "match_current";
    const retSpendModeInactive = activePlanMode === "solve_spend";
    setWrapperInactiveState("prof-retirement-spend-mode-wrap", retSpendModeInactive, [
      "prof-retirement-spend-mode",
    ]);
    const plannedSpendInactive =
      activePlanMode === "solve_spend" || retSpendMode !== "planned_budget";
    setWrapperInactiveState("prof-planned-retirement-spend-wrap", plannedSpendInactive, [
      "prof-planned-retirement-spend",
    ]);
    const swrInactive = hhAllRetired && activePlanMode === "fixed_both";
    setWrapperInactiveState("prof-swr-wrap", swrInactive, ["prof-swr"]);

    const sweepSel = document.getElementById("prof-defensive-sweep-select");
    const sweepCustomWrap = document.getElementById("prof-defensive-sweep-custom-wrap");
    if (sweepCustomWrap && sweepSel) {
      sweepCustomWrap.hidden = sweepSel.value !== "__custom__";
    }

    const spendingPolicy = document.getElementById("prof-spending-policy")?.value || "fixed";
    const guardrailsInactive = spendingPolicy !== "dynamic";
    setWrapperInactiveState("prof-guardrails-fields-wrap", guardrailsInactive, [
      "prof-swr-adjustment",
      "prof-change-cap-upper",
      "prof-change-cap-lower",
      "prof-withdrawal-floor",
    ]);
    for (const [hId, activeText, inactiveText] of [
      [
        "prof-swr-adjustment-hint",
        "How strongly yearly spending responds to portfolio gains or losses (0–200%, default 50%).",
        "Inactive — select 'Flexible spending guardrails' above to adjust return sharing.",
      ],
      [
        "prof-change-cap-upper-hint",
        "Maximum real year-over-year spending raise (0–50%, default 5.0%).",
        "Inactive — select 'Flexible spending guardrails' above to cap annual spending increases.",
      ],
      [
        "prof-change-cap-lower-hint",
        "Maximum real year-over-year spending cut (0–50%, default 2.5%).",
        "Inactive — select 'Flexible spending guardrails' above to cap annual spending decreases.",
      ],
      [
        "prof-withdrawal-floor-hint",
        "Minimum spending as a % of your starting retirement target (0–100%, default 90%).",
        "Inactive — select 'Flexible spending guardrails' above to set a minimum spending floor.",
      ],
    ]) {
      setHintText(hId, guardrailsInactive ? inactiveText : activeText, true);
    }

    const swrHintEl = document.getElementById("prof-swr-hint");
    const retSpendModeHintEl = document.getElementById("prof-retirement-spend-mode-hint");
    const plannedSpendHintEl = document.getElementById("prof-planned-retirement-spend-hint");
    const planModeHintEl = document.getElementById("prof-retirement-planning-mode-hint");
    if (swrHintEl || retSpendModeHintEl || plannedSpendHintEl || planModeHintEl) {
      const coreSpend = Math.max(
        0,
        Number(cf.permanent_core_annual_spend ?? cf.core_annual_spend ?? 0)
      );
      const amortCapex = Number(cf.amortized_capex_annual || 0);
      const ongoingDelta = Number(cf.active_ongoing_spend_delta || 0);
      const capexPlusDelta = amortCapex + ongoingDelta;
      const plannedRaw = String(
        document.getElementById("prof-planned-retirement-spend")?.value ?? ""
      ).trim();
      const plannedParsed = plannedRaw === "" ? 0 : Number(plannedRaw);
      const effectiveRetBase =
        retSpendMode === "planned_budget"
          ? Number.isFinite(plannedParsed)
            ? Math.max(0, plannedParsed)
            : 0
          : coreSpend;
      const annualSpend = Math.max(0, effectiveRetBase + capexPlusDelta);
      const swrRaw = String(document.getElementById("prof-swr")?.value ?? "").trim();
      const swrPct = swrRaw === "" ? NaN : Number(swrRaw);
      const isNomSettings = document.getElementById("prof-dollars-mode")?.value === "nominal";

      const liquidNw = Math.max(
        0,
        Number(WC.state.payload?.widgets?.net_worth_buckets?.liquid_net_worth || 0)
      );
      const retiredSolvedSpend =
        Number.isFinite(swrPct) && swrPct > 0 ? liquidNw * (swrPct / 100) : 0;
      const buildRetiredSolveSpendHint = () => {
        if (!Number.isFinite(swrPct) || swrPct <= 0) {
          return "Enter a withdrawal rate above 0% to solve annual retirement spending from your current liquid net worth.";
        }
        const capexSplitPart =
          capexPlusDelta > 0.5
            ? ` (${fmtCurrency(
                Math.max(0, retiredSolvedSpend - capexPlusDelta)
              )} base budget + ${fmtCurrency(capexPlusDelta)} Big Purchases)`
            : "";
        return `${swrPct.toFixed(1)}% of ${fmtCurrency(
          liquidNw
        )} current liquid net worth = ${fmtCurrency(
          retiredSolvedSpend
        )}/yr retirement spending${capexSplitPart}.`;
      };

      if (planModeHintEl) {
        if (hhAllRetired) {
          if (activePlanMode === "solve_spend") {
            planModeHintEl.textContent = buildRetiredSolveSpendHint();
          } else {
            planModeHintEl.textContent =
              liquidNw > 0
                ? `Using your ${fmtCurrency(annualSpend)}/yr spending budget (${(
                    (annualSpend / liquidNw) *
                    100
                  ).toFixed(1)}% of ${fmtCurrency(liquidNw)} current liquid net worth).`
                : `Using your ${fmtCurrency(annualSpend)}/yr spending budget.`;
          }
        } else if (activePlanMode === "solve_age") {
          if (canUseSolvedTelemetry) {
            const spAgePart =
              hasPartner &&
              solvedPlan.solved_spouse_retirement_age !== null &&
              solvedPlan.solved_spouse_retirement_age !== undefined
                ? ` / ${solvedPlan.solved_spouse_retirement_age}`
                : "";
            const tgtSp = isNomSettings
              ? Number(
                  solvedPlan.nominal_target_annual_spending ??
                    solvedPlan.target_annual_spending ??
                    annualSpend
                )
              : Number(solvedPlan.target_annual_spending ?? annualSpend);
            if (solvedPlan.already_fi) {
              planModeHintEl.textContent = `Solved retirement age: Reached today — Age ${solvedPlan.solved_retirement_age}${spAgePart} (${solvedPlan.solved_retirement_year}) for ${fmtCurrency(tgtSp)}/yr target spending.`;
            } else if (solvedPlan.fi_reachable_within_45y) {
              const medYrsTxt = Number(solvedPlan.median_years_to_fi || 0).toFixed(1);
              const p90Part = solvedPlan.p90_retirement_age
                ? `; 90th pct age ${solvedPlan.p90_retirement_age}`
                : "";
              planModeHintEl.textContent = `Solved retirement age: Age ${solvedPlan.solved_retirement_age}${spAgePart} (${solvedPlan.solved_retirement_year}, median ${medYrsTxt} yrs${p90Part}) for ${fmtCurrency(tgtSp)}/yr target spending.`;
            } else {
              planModeHintEl.textContent = `Target FI exceeds 45-year savings window — clamped to age ${solvedPlan.solved_retirement_age}${spAgePart} (${solvedPlan.solved_retirement_year}) for ${fmtCurrency(tgtSp)}/yr target spending.`;
            }
          } else {
            planModeHintEl.textContent = `Solves your median retirement age and calendar year from ${fmtCurrency(
              annualSpend
            )}/yr target spending (retirement age inputs disabled while active).`;
          }
        } else if (activePlanMode === "solve_spend") {
          if (canUseSolvedTelemetry) {
            const medSp = isNomSettings
              ? Number(
                  solvedPlan.nominal_solved_annual_spending ?? solvedPlan.solved_annual_spending ?? 0
                )
              : Number(solvedPlan.solved_annual_spending ?? 0);
            const p25Sp = isNomSettings
              ? Number(solvedPlan.nominal_p25_annual_spending ?? solvedPlan.p25_annual_spending ?? 0)
              : Number(solvedPlan.p25_annual_spending ?? 0);
            const p75Sp = isNomSettings
              ? Number(solvedPlan.nominal_p75_annual_spending ?? solvedPlan.p75_annual_spending ?? 0)
              : Number(solvedPlan.p75_annual_spending ?? 0);
            const spAgePart =
              hasPartner &&
              solvedPlan.spouse_retirement_age !== null &&
              solvedPlan.spouse_retirement_age !== undefined
                ? ` / ${solvedPlan.spouse_retirement_age}`
                : "";
            const dolLbl = isNomSettings ? "Future Nominal $" : "Today's Real $";
            planModeHintEl.textContent = `Achievable spending at age ${solvedPlan.retirement_age}${spAgePart} (${solvedPlan.retirement_year}): ${fmtCurrency(
              medSp
            )}/yr median (25th–75th pct: ${fmtCurrency(p25Sp)} – ${fmtCurrency(
              p75Sp
            )}/yr, ${dolLbl}).`;
          } else {
            const estRetYr = Math.max(
              p1EffRetYear,
              hasPartner && !p2Ret ? p2EffRetYear : p1EffRetYear
            );
            const spPart = hasPartner && !p2Ret ? ` / ${p2EffRetAge}` : "";
            planModeHintEl.textContent = `Solves achievable annual retirement spending (median + 25th–75th pct) at age ${p1EffRetAge}${spPart} (${estRetYr}).`;
          }
        } else {
          planModeHintEl.textContent =
            "Enter both your planned retirement age(s) and retirement spending target independently.";
        }
      }

      if (retSpendModeHintEl) {
        if (retSpendModeInactive) {
          retSpendModeHintEl.textContent =
            "Inactive — yearly retirement spending is solved from your target withdrawal rate.";
        } else if (retSpendMode === "planned_budget") {
          retSpendModeHintEl.textContent =
            capexPlusDelta > 0.5
              ? `Uses your ${fmtCurrency(effectiveRetBase)}/yr custom budget + ${fmtCurrency(
                  capexPlusDelta
                )}/yr annualized Big Purchases = ${fmtCurrency(annualSpend)}/yr.`
              : `Base annual retirement budget in today's dollars (${fmtCurrency(
                  effectiveRetBase
                )}/yr).`;
        } else {
          retSpendModeHintEl.textContent =
            capexPlusDelta > 0.5
              ? `Uses trailing 12-month non-loan spending (${fmtCurrency(
                  coreSpend
                )}/yr) + annualized Big Purchases (${fmtCurrency(
                  capexPlusDelta
                )}/yr) = ${fmtCurrency(
                  annualSpend
                )}/yr. Choose "Planned retirement budget" to enter a different retirement spend.`
              : `Uses trailing 12-month non-loan spending (${fmtCurrency(
                  coreSpend
                )}/yr). Choose "Planned retirement budget" to enter a different retirement spend.`;
        }
      }

      if (plannedSpendHintEl) {
        if (activePlanMode === "solve_spend") {
          if (hhAllRetired && Number.isFinite(swrPct) && swrPct > 0) {
            const solvedBase = Math.max(0, retiredSolvedSpend - capexPlusDelta);
            plannedSpendHintEl.textContent = `Inactive — solved from withdrawal rate (${fmtCurrency(
              solvedBase
            )}/yr base budget).`;
          } else if (
            !hhAllRetired &&
            canUseSolvedTelemetry &&
            solvedPlan.solved_base_budget !== null &&
            solvedPlan.solved_base_budget !== undefined
          ) {
            const solvedBase = Math.max(0, Number(solvedPlan.solved_base_budget || 0));
            plannedSpendHintEl.textContent = `Inactive — solved from withdrawal rate (${fmtCurrency(
              solvedBase
            )}/yr base budget).`;
          } else {
            plannedSpendHintEl.textContent =
              "Inactive — solved from your target withdrawal rate.";
          }
        } else if (retSpendMode !== "planned_budget") {
          plannedSpendHintEl.textContent =
            "Select 'Planned retirement budget' to enter a custom $/yr amount";
        } else {
          plannedSpendHintEl.textContent = "Base annual retirement budget in today's dollars.";
        }
        plannedSpendHintEl.hidden = false;
      }

      if (swrHintEl) {
        if (swrInactive) {
          swrHintEl.textContent =
            liquidNw > 0
              ? `Inactive — implied withdrawal rate: ${(
                  (annualSpend / liquidNw) *
                  100
                ).toFixed(1)}% (${fmtCurrency(annualSpend)}/yr of ${fmtCurrency(
                  liquidNw
                )} current liquid net worth).`
              : `Inactive while retired in Enter both age & spend mode (${fmtCurrency(
                  annualSpend
                )}/yr spending budget).`;
        } else if (hhAllRetired && activePlanMode === "solve_spend") {
          swrHintEl.textContent = buildRetiredSolveSpendHint();
        } else if (!Number.isFinite(swrPct) || swrPct <= 0) {
          swrHintEl.textContent =
            "Enter a withdrawal rate above 0% to size your Target FI nest egg and set the Overview benchmark rate.";
        } else if (!hhAllRetired && activePlanMode === "solve_spend") {
          if (canUseSolvedTelemetry) {
            const medSp = isNomSettings
              ? Number(
                  solvedPlan.nominal_solved_annual_spending ?? solvedPlan.solved_annual_spending ?? 0
                )
              : Number(solvedPlan.solved_annual_spending ?? 0);
            const p25Sp = isNomSettings
              ? Number(solvedPlan.nominal_p25_annual_spending ?? solvedPlan.p25_annual_spending ?? 0)
              : Number(solvedPlan.p25_annual_spending ?? 0);
            const p75Sp = isNomSettings
              ? Number(solvedPlan.nominal_p75_annual_spending ?? solvedPlan.p75_annual_spending ?? 0)
              : Number(solvedPlan.p75_annual_spending ?? 0);
            swrHintEl.textContent = `Achievable spending at ${swrPct.toFixed(
              1
            )}% withdrawal rate: ${fmtCurrency(medSp)}/yr median (25th–75th pct: ${fmtCurrency(
              p25Sp
            )} – ${fmtCurrency(p75Sp)}/yr).`;
          } else {
            swrHintEl.textContent = `Applies ${swrPct.toFixed(
              1
            )}% withdrawal rate to your projected retirement portfolio to solve achievable annual spending (median + 25th–75th pct).`;
          }
        } else {
          const multiplier = 100 / swrPct;
          const targetFi = annualSpend / (swrPct / 100);
          if (retSpendMode === "planned_budget") {
            swrHintEl.textContent =
              capexPlusDelta > 0.5
                ? `Target FI nest egg: ${fmtCurrency(targetFi)} (${multiplier.toFixed(
                    1
                  )}× ${fmtCurrency(annualSpend)}/yr: ${fmtCurrency(
                    effectiveRetBase
                  )} budget + ${fmtCurrency(capexPlusDelta)} Big Purchases).`
                : `Target FI nest egg: ${fmtCurrency(targetFi)} (${multiplier.toFixed(
                    1
                  )}× ${fmtCurrency(annualSpend)}/yr planned budget).`;
          } else {
            swrHintEl.textContent =
              capexPlusDelta > 0.5
                ? `Target FI nest egg: ${fmtCurrency(targetFi)} (${multiplier.toFixed(
                    1
                  )}× ${fmtCurrency(annualSpend)}/yr: ${fmtCurrency(
                    coreSpend
                  )} 12m register + ${fmtCurrency(capexPlusDelta)} Big Purchases).`
                : `Target FI nest egg: ${fmtCurrency(targetFi)} (${multiplier.toFixed(
                    1
                  )}× ${fmtCurrency(annualSpend)}/yr from 12m register).`;
          }
        }
      }
    }

    const currentSlug = String(WC.state.payload?.datafiles?.active_slug || "my_household");
    if (LAST_STARTING_ESTIMATES_SLUG !== null && LAST_STARTING_ESTIMATES_SLUG !== currentSlug) {
      MANUAL_STARTING_ESTIMATES_OPEN = null;
      LAST_LIVE_BOOTSTRAP_ELIGIBLE = null;
    }
    LAST_STARTING_ESTIMATES_SLUG = currentSlug;

    const threshEl = document.getElementById("prof-bootstrap-threshold");
    if (threshEl) threshEl.disabled = false;
    const rawThresh =
      threshEl && threshEl.value !== ""
        ? Number(threshEl.value)
        : Number(WC.state.payload?.user_profile?.bootstrap_threshold_months ?? 12);
    const threshMonths = [0, 3, 6, 12].includes(rawThresh) ? rawThresh : 12;

    syncTaxHealthcareAndDeductionsDynamicState({
      setWrapperInactiveState,
      setHintText,
      nowYr,
      p1AgeNum,
      p2AgeNum,
      hasPartner,
      cf,
      threshMonths,
    });
    const regMos = Number(cf.register_history_months ?? 0);
    const liveBootstrapEligible = threshMonths > 0 && regMos < threshMonths;
    if (liveBootstrapEligible && LAST_LIVE_BOOTSTRAP_ELIGIBLE === false) {
      MANUAL_STARTING_ESTIMATES_OPEN = null;
    }
    LAST_LIVE_BOOTSTRAP_ELIGIBLE = liveBootstrapEligible;
    const showStartingEst =
      MANUAL_STARTING_ESTIMATES_OPEN === null
        ? liveBootstrapEligible
        : Boolean(MANUAL_STARTING_ESTIMATES_OPEN);

    const startEstFieldset = document.getElementById("starting-estimates-fieldset");
    if (startEstFieldset) startEstFieldset.hidden = false;
    setStartingEstimatesAccordionOpenProgrammatically(showStartingEst);

    const startTitleText =
      threshMonths === 0
        ? "Starting Cash-Flow Estimates (Register Only — Starting Estimates Off)"
        : `Starting Cash-Flow Estimates (Used Until Register Reaches ${threshMonths} Months)`;
    setHintText("starting-estimates-summary-title", startTitleText, true);
    setHintText("starting-estimates-legend", startTitleText, true);
    const startSummaryBadgeEl = document.getElementById("starting-estimates-summary-badge");
    if (startSummaryBadgeEl) {
      startSummaryBadgeEl.className = liveBootstrapEligible ? "badge-green" : "badge-muted";
      startSummaryBadgeEl.textContent = liveBootstrapEligible ? "Active" : "Inactive";
    }
    setHintText(
      "starting-estimates-status-note",
      threshMonths === 0
        ? "Inactive: register-only mode (0 months threshold) — Overview and Projections use only recorded register entries."
        : liveBootstrapEligible
        ? `Active now: register has ${regMos.toFixed(1)} months of cash-flow history — switches automatically to register data at ${threshMonths} months.`
        : `Inactive: register has ${regMos.toFixed(1)} months of cash-flow history (threshold: ${threshMonths} months) — 100% register-driven.`,
      true
    );
    const inactiveStartingWorking = hhAllRetired || threshMonths === 0;
    const inactiveStartingSpend = threshMonths === 0;
    const workingInactiveReason =
      threshMonths === 0
        ? "Inactive — register-only mode (0 months threshold) is selected."
        : "Inactive while all household members are Retired.";
    for (const [wId, inpId, hId] of [
      ["prof-starting-net-pay-wrap", "prof-starting-net-pay", "prof-starting-net-pay-hint"],
      ["prof-starting-trad-contrib-wrap", "prof-starting-trad-contrib", "prof-starting-trad-contrib-hint"],
      ["prof-starting-roth-contrib-wrap", "prof-starting-roth-contrib", "prof-starting-roth-contrib-hint"],
    ]) {
      setWrapperInactiveState(wId, inactiveStartingWorking, [inpId]);
      setHintText(hId, inactiveStartingWorking ? workingInactiveReason : "", inactiveStartingWorking);
    }
    setWrapperInactiveState("prof-starting-spending-wrap", inactiveStartingSpend, [
      "prof-starting-spending",
    ]);
    setHintText(
      "prof-starting-spending-hint",
      inactiveStartingSpend
        ? "Inactive — register-only mode (0 months threshold) is selected."
        : "",
      inactiveStartingSpend
    );
    applyStaticDemoSettingsLock();
  }

  function isControlHidden(el) {
    let cur = el;
    while (cur && cur.id !== "profile-form") {
      if (cur.hidden) return true;
      cur = cur.parentElement;
    }
    return false;
  }

  function isControlInactive(el) {
    return !el || Boolean(el.disabled) || isControlHidden(el);
  }

  function expandDetailsAncestors(el) {
    let cur = el ? el.parentElement : null;
    while (cur && cur.id !== "profile-form") {
      if (String(cur.tagName || "").toUpperCase() === "DETAILS") {
        cur.open = true;
      }
      cur = cur.parentElement;
    }
  }

  function ensureDetailsAncestorsStayOpen(el) {
    if (!el) return;
    expandDetailsAncestors(el);
    if (typeof queueMicrotask === "function") {
      queueMicrotask(() => expandDetailsAncestors(el));
    }
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => expandDetailsAncestors(el));
    }
  }

  function failProfileField(el, msg, { focusInvalid = false } = {}) {
    if (el) {
      ensureDetailsAncestorsStayOpen(el);
      syncFieldAriaInvalid(el, true);
      if (focusInvalid && typeof el.focus === "function") {
        el.focus();
      }
    }
    showProfileErrorBanner(msg);
    return { valid: false, payload: null };
  }

  function buildAndValidateProfilePayload(profForm, { focusInvalid = false } = {}) {
    const controls = Array.from(profForm.querySelectorAll("input, select, textarea"));
    controls.forEach((c) => syncFieldAriaInvalid(c, false));

    const bounds = getProfileBounds();
    const failField = (el, msg) => failProfileField(el, msg, { focusInvalid });

    const p1NameEl = document.getElementById("prof-p1-name");
    const rawP1Name = String(p1NameEl?.value ?? "").trim();
    if (!rawP1Name || rawP1Name.length > bounds.name_max_len) {
      return failField(p1NameEl, `Enter a name or label for Person 1 (1–${bounds.name_max_len} characters).`);
    }

    const tzEl = document.getElementById("prof-user-timezone");
    const rawUserTz = String((tzEl && String(tzEl.value ?? "").trim()) || resolveActiveFormTimezone()).trim();
    if (!rawUserTz || rawUserTz.length > bounds.user_timezone_max_len) {
      return failField(tzEl, `Select a valid household time zone (1–${bounds.user_timezone_max_len} characters).`);
    }

    const nowYr = Number(WC.fmt.todayIsoLocal(rawUserTz).slice(0, 4));
    const [minBirthYear, maxBirthYear] = WC.bounds.birthYearRange(nowYr);
    const [minAgeOffset, maxAgeOffset] = bounds.age_offset_bounds;

    const by1El = document.getElementById("prof-birth-year");
    const birthYearRaw = String(by1El?.value ?? "").trim();
    const derivedP1Age = computeAgeFromBirthYear(birthYearRaw, rawUserTz);
    if (derivedP1Age === null || derivedP1Age < minAgeOffset || derivedP1Age > maxAgeOffset) {
      return failField(by1El, `Enter a valid 4-digit birth year (${minBirthYear}–${maxBirthYear}).`);
    }
    const p1BirthYear = Number(birthYearRaw);

    const rawFilingStatus = String(document.getElementById("prof-filing-status")?.value || "married_filing_jointly").trim().toLowerCase();
    const hasPartner = WC.isJointPartnerActive(rawFilingStatus, Boolean(document.getElementById("prof-has-partner")?.checked));
    const p2NameEl = document.getElementById("prof-p2-name");
    const rawP2Name = String(p2NameEl?.value ?? "").trim();
    if (hasPartner && (!rawP2Name || rawP2Name.length > bounds.name_max_len)) {
      return failField(p2NameEl, `Enter a name or label for Person 2 (1–${bounds.name_max_len} characters).`);
    }
    if (!hasPartner && rawP2Name.length > bounds.name_max_len) {
      return failField(p2NameEl, `Second person name must be at most ${bounds.name_max_len} characters.`);
    }

    const by2El = document.getElementById("prof-spouse-birth-year");
    const spouseBirthYearRaw = String(by2El?.value ?? "").trim();
    const parsedP2Age = computeAgeFromBirthYear(spouseBirthYearRaw, rawUserTz);
    if (hasPartner && (parsedP2Age === null || parsedP2Age < minAgeOffset || parsedP2Age > maxAgeOffset)) {
      return failField(by2El, `Enter a valid 4-digit second person birth year (${minBirthYear}–${maxBirthYear}).`);
    }
    const parsedP2BirthYear = parsedP2Age !== null ? Number(spouseBirthYearRaw) : null;
    const savedSpouseBirthYear = WC.state.payload?.user_profile?.spouse_birth_year ?? null;
    const derivedP2Age = parsedP2Age ?? Number(WC.state.payload?.user_profile?.spouse_age || 46);

    for (const ctrl of controls) {
      if (isControlInactive(ctrl)) continue;
      if (typeof ctrl.checkValidity === "function" && !ctrl.checkValidity()) {
        const lbl = (ctrl.id && profForm.querySelector(`label[for="${ctrl.id}"]`)?.textContent?.trim()) || ctrl.name || "Field";
        return failField(ctrl, ctrl.validationMessage ? `${lbl}: ${ctrl.validationMessage}` : `Enter a valid value for ${lbl}.`);
      }
    }

    const [retMin, retMax] = bounds.retirement_age;
    const p1Ret = document.getElementById("prof-is-retired")?.value === "true";
    const p2Ret = document.getElementById("prof-spouse-is-retired")?.value === "true";
    const hhAllRetiredPayload = p1Ret && (!hasPartner || p2Ret);
    const rawPlanModePayload = String(document.getElementById("prof-retirement-planning-mode")?.value || WC.state.payload?.user_profile?.retirement_planning_mode || "fixed_both").trim().toLowerCase();
    let planningModeVal = ["fixed_both", "solve_age", "solve_spend"].includes(rawPlanModePayload) ? rawPlanModePayload : "fixed_both";
    if (hhAllRetiredPayload && planningModeVal === "solve_age") planningModeVal = "fixed_both";
    const isSolveAgeActive = !hhAllRetiredPayload && planningModeVal === "solve_age";

    const retAgeEl = document.getElementById("prof-ret-age");
    const rawRetAgeStr = String(retAgeEl?.value ?? "").trim();
    const rawRetAge = rawRetAgeStr === "" ? NaN : Number(rawRetAgeStr);
    let retAgeVal = Number(WC.state.payload?.user_profile?.retirement_age ?? 54);
    if (!p1Ret && !isSolveAgeActive) {
      if (!Number.isInteger(rawRetAge) || rawRetAge < retMin || rawRetAge > retMax) {
        return failField(retAgeEl, `Planned retirement age must be a whole number between ${retMin} and ${retMax}.`);
      }
      retAgeVal = rawRetAge;
    } else if (Number.isInteger(rawRetAge) && rawRetAge >= retMin && rawRetAge <= retMax) {
      retAgeVal = rawRetAge;
    }

    const spRetAgeEl = document.getElementById("prof-spouse-ret-age");
    const rawSpRetAgeStr = String(spRetAgeEl?.value ?? "").trim();
    const rawSpRetAge = rawSpRetAgeStr === "" ? NaN : Number(rawSpRetAgeStr);
    let spouseRetAgeVal = Number(WC.state.payload?.user_profile?.spouse_retirement_age ?? retAgeVal);
    if (hasPartner && !p2Ret && !isSolveAgeActive) {
      if (!Number.isInteger(rawSpRetAge) || rawSpRetAge < retMin || rawSpRetAge > retMax) {
        return failField(spRetAgeEl, `Second person retirement age must be a whole number between ${retMin} and ${retMax}.`);
      }
      spouseRetAgeVal = rawSpRetAge;
    } else if (Number.isInteger(rawSpRetAge) && rawSpRetAge >= retMin && rawSpRetAge <= retMax) {
      spouseRetAgeVal = rawSpRetAge;
    }

    const [endMin, endMax] = bounds.plan_end_age;
    const endAgeEl = document.getElementById("prof-end-age");
    const endAgeRaw = String(endAgeEl?.value ?? "").trim();
    const endAgeVal = endAgeRaw === "" ? NaN : Number(endAgeRaw);
    if (!Number.isInteger(endAgeVal) || endAgeVal < endMin || endAgeVal > endMax) {
      return failField(endAgeEl, `Plan through age must be a whole number between ${endMin} and ${endMax}.`);
    }
    if (endAgeVal <= derivedP1Age) {
      return failField(endAgeEl, `Plan through Person 1 age (${endAgeVal}) must be greater than Person 1's current age (${derivedP1Age}).`);
    }
    if (isSolveAgeActive && !p1Ret && retAgeVal >= endAgeVal) {
      retAgeVal = Math.max(retMin, Math.min(retMax, Math.max(derivedP1Age, endAgeVal - 1)));
    } else if (!p1Ret && retAgeVal > derivedP1Age && retAgeVal >= endAgeVal) {
      return failField(endAgeEl, `Plan through Person 1 age (${endAgeVal}) must be greater than Person 1's planned retirement age (${retAgeVal}).`);
    }

    const spouseEndAgeEl = document.getElementById("prof-spouse-end-age");
    const spouseEndAgeRaw = String(spouseEndAgeEl?.value ?? "").trim();
    const parsedSpouseEndAge = spouseEndAgeRaw === "" ? NaN : Number(spouseEndAgeRaw);
    let spouseEndAgeVal = Number(WC.state.payload?.user_profile?.spouse_plan_end_age ?? 95);
    if (hasPartner) {
      if (!Number.isInteger(parsedSpouseEndAge) || parsedSpouseEndAge < endMin || parsedSpouseEndAge > endMax) {
        return failField(spouseEndAgeEl, `Plan through second person age must be a whole number between ${endMin} and ${endMax}.`);
      }
      if (parsedSpouseEndAge <= derivedP2Age) {
        return failField(spouseEndAgeEl, `Plan through second person age (${parsedSpouseEndAge}) must be greater than second person's current age (${derivedP2Age}).`);
      }
      if (isSolveAgeActive && !p2Ret && spouseRetAgeVal >= parsedSpouseEndAge) {
        spouseRetAgeVal = Math.max(retMin, Math.min(retMax, Math.max(derivedP2Age, parsedSpouseEndAge - 1)));
      } else if (!p2Ret && spouseRetAgeVal > derivedP2Age && spouseRetAgeVal >= parsedSpouseEndAge) {
        return failField(spouseEndAgeEl, `Plan through second person age (${parsedSpouseEndAge}) must be greater than second person's planned retirement age (${spouseRetAgeVal}).`);
      }
      spouseEndAgeVal = parsedSpouseEndAge;
    } else if (Number.isInteger(parsedSpouseEndAge) && parsedSpouseEndAge >= endMin && parsedSpouseEndAge <= endMax) {
      spouseEndAgeVal = parsedSpouseEndAge;
    }

    const readIntRange = (id, minV, maxV, fallbackVal, label, { enforceAlways = true } = {}) => {
      const el = document.getElementById(id);
      if (!el) return { ok: true, value: fallbackVal };
      const raw = String(el.value ?? "").trim();
      const parsed = raw === "" ? NaN : Number(raw);
      const isOk = Number.isInteger(parsed) && parsed >= minV && parsed <= maxV;
      if (enforceAlways || !isControlInactive(el)) {
        if (!isOk) return { ok: false, el, errMsg: `${label} must be a whole number between ${minV} and ${maxV}.` };
        return { ok: true, value: parsed, el };
      }
      return { ok: true, value: isOk ? parsed : fallbackVal, el };
    };

    const readFloatRange = (id, minV, maxV, fallbackVal, label, { allowEmptyZero = false, enforceAlways = true } = {}) => {
      const el = document.getElementById(id);
      if (!el) return { ok: true, value: fallbackVal };
      const raw = String(el.value ?? "").trim();
      const parsed = raw === "" ? (allowEmptyZero ? 0 : NaN) : Number(raw);
      const isOk = Number.isFinite(parsed) && parsed >= minV && (maxV === null || parsed <= maxV);
      if (enforceAlways || !isControlInactive(el)) {
        if (!isOk) return { ok: false, el, errMsg: `${label} must be ${maxV === null ? `${minV} or greater` : `between ${minV} and ${maxV}`}.` };
        return { ok: true, value: parsed, el };
      }
      return { ok: true, value: isOk ? parsed : fallbackVal, el };
    };

    const [ssMin, ssMax] = bounds.ss_claim_age;
    const [penSMin, penSMax] = bounds.pension_start_age;
    const [penEMin, penEMax] = bounds.pension_end_age;

    const p1SsFraChk = readFloatRange("prof-ss-fra", 0, bounds.ss_annual_fra_max, Number(WC.state.payload?.user_profile?.ss_annual_fra ?? 0), "Person 1 Social Security at age 67", { allowEmptyZero: true });
    if (!p1SsFraChk.ok) return failField(p1SsFraChk.el, p1SsFraChk.errMsg);

    const p1SsAgeChk = readIntRange("prof-ss-age", ssMin, ssMax, Number(WC.state.payload?.user_profile?.ss_claim_age ?? 67), "Person 1 Social Security start age");
    if (!p1SsAgeChk.ok) return failField(p1SsAgeChk.el, p1SsAgeChk.errMsg);

    const p1PenChk = readFloatRange("prof-pension", 0, bounds.pension_annual_max, Number(WC.state.payload?.user_profile?.pension_annual ?? 0), "Person 1 annual pension", { allowEmptyZero: true });
    if (!p1PenChk.ok) return failField(p1PenChk.el, p1PenChk.errMsg);

    const p1PenStartChk = readIntRange("prof-pension-start", penSMin, penSMax, Number(WC.state.payload?.user_profile?.pension_start_age ?? 65), "Person 1 pension start age", { enforceAlways: false });
    if (!p1PenStartChk.ok) return failField(p1PenStartChk.el, p1PenStartChk.errMsg);

    const p1PenEndChk = readIntRange("prof-pension-end", penEMin, penEMax, Number(WC.state.payload?.user_profile?.pension_end_age ?? 95), "Person 1 pension end age", { enforceAlways: false });
    if (!p1PenEndChk.ok) return failField(p1PenEndChk.el, p1PenEndChk.errMsg);
    let p1PenStartVal = p1PenStartChk.value;
    let p1PenEndVal = p1PenEndChk.value;
    if (p1PenEndChk.el && !isControlInactive(p1PenEndChk.el) && p1PenEndVal < p1PenStartVal) {
      return failField(p1PenEndChk.el, `Pension end age (${p1PenEndVal}) cannot be earlier than pension start age (${p1PenStartVal}).`);
    }
    if (p1PenEndVal < p1PenStartVal) {
      const savedPenS1 = Number(WC.state.payload?.user_profile?.pension_start_age ?? 65);
      const savedPenE1 = Number(WC.state.payload?.user_profile?.pension_end_age ?? 95);
      p1PenStartVal = savedPenS1;
      p1PenEndVal = Math.max(savedPenS1, savedPenE1);
    }

    const p2SsFraChk = readFloatRange("prof-spouse-ss-fra", 0, bounds.spouse_ss_annual_fra_max, Number(WC.state.payload?.user_profile?.spouse_ss_annual_fra ?? 0), "Second person Social Security at age 67", { allowEmptyZero: true, enforceAlways: hasPartner });
    if (!p2SsFraChk.ok) return failField(p2SsFraChk.el, p2SsFraChk.errMsg);

    const p2SsAgeChk = readIntRange("prof-spouse-ss-age", ssMin, ssMax, Number(WC.state.payload?.user_profile?.spouse_ss_claim_age ?? 67), "Second person Social Security start age", { enforceAlways: hasPartner });
    if (!p2SsAgeChk.ok) return failField(p2SsAgeChk.el, p2SsAgeChk.errMsg);

    const p2PenChk = readFloatRange("prof-spouse-pension", 0, bounds.spouse_pension_annual_max, Number(WC.state.payload?.user_profile?.spouse_pension_annual ?? 0), "Second person annual pension", { allowEmptyZero: true, enforceAlways: hasPartner });
    if (!p2PenChk.ok) return failField(p2PenChk.el, p2PenChk.errMsg);

    const p2PenStartChk = readIntRange("prof-spouse-pension-start", penSMin, penSMax, Number(WC.state.payload?.user_profile?.spouse_pension_start_age ?? 65), "Second person pension start age", { enforceAlways: false });
    if (!p2PenStartChk.ok) return failField(p2PenStartChk.el, p2PenStartChk.errMsg);

    const p2PenEndChk = readIntRange("prof-spouse-pension-end", penEMin, penEMax, Number(WC.state.payload?.user_profile?.spouse_pension_end_age ?? 95), "Second person pension end age", { enforceAlways: false });
    if (!p2PenEndChk.ok) return failField(p2PenEndChk.el, p2PenEndChk.errMsg);
    let p2PenStartVal = p2PenStartChk.value;
    let p2PenEndVal = p2PenEndChk.value;
    if (hasPartner && p2PenEndChk.el && !isControlInactive(p2PenEndChk.el) && p2PenEndVal < p2PenStartVal) {
      return failField(p2PenEndChk.el, `Second person pension end age (${p2PenEndVal}) cannot be earlier than pension start age (${p2PenStartVal}).`);
    }
    if (p2PenEndVal < p2PenStartVal) {
      const savedPenS2 = Number(WC.state.payload?.user_profile?.spouse_pension_start_age ?? 65);
      const savedPenE2 = Number(WC.state.payload?.user_profile?.spouse_pension_end_age ?? 95);
      p2PenStartVal = savedPenS2;
      p2PenEndVal = Math.max(savedPenS2, savedPenE2);
    }

    const [hhMin, hhMax] = bounds.household_size;
    const hhSizeChk = readIntRange("prof-household-size", hhMin, hhMax, Number(WC.state.payload?.user_profile?.household_size ?? (hasPartner ? 2 : 1)), "People in tax household");
    if (!hhSizeChk.ok) return failField(hhSizeChk.el, hhSizeChk.errMsg);

    const [swrMin, swrMax] = bounds.swr_target_pct;
    const swrEl = document.getElementById("prof-swr");
    const swrRaw = String(swrEl?.value ?? "").trim();
    const parsedSwr = swrRaw === "" ? NaN : Number(swrRaw);
    const swrIsOk = Number.isFinite(parsedSwr) && parsedSwr >= swrMin && parsedSwr <= swrMax;
    let swrVal = Number(WC.state.payload?.user_profile?.swr_target_pct ?? 4.0);
    if (swrEl && !isControlInactive(swrEl)) {
      if (!swrIsOk) return failField(swrEl, `Target withdrawal rate must be between ${swrMin}% and ${swrMax}%.`);
      swrVal = parsedSwr;
    } else if (swrIsOk) {
      swrVal = parsedSwr;
    }

    const [infMin, infMax] = bounds.inflation_rate_pct;
    const infRateEl = document.getElementById("prof-inflation-rate");
    let inflationRateDecimal = Number(WC.state.payload?.user_profile?.inflation_rate ?? 0.025);
    if (infRateEl) {
      const rawInfRate = String(infRateEl.value ?? "").trim();
      const parsedInfPct = rawInfRate === "" ? NaN : Number(rawInfRate);
      if (!Number.isFinite(parsedInfPct) || parsedInfPct < infMin || parsedInfPct > infMax) {
        return failField(infRateEl, infMin === 0 && infMax === 20 ? "Long-term inflation rate (%) must be between 0% and 20%." : `Long-term inflation rate (%) must be between ${infMin}% and ${infMax}%.`);
      }
      inflationRateDecimal = parsedInfPct / 100;
    }

    const guardrailSpecs = [
      {
        id: "prof-swr-adjustment",
        key: "swr_adjustment",
        min: bounds.swr_adjustment[0],
        max: bounds.swr_adjustment[1],
        defaultVal: 50,
        errMsg: `Return sharing (%) must be between ${bounds.swr_adjustment[0]}% and ${bounds.swr_adjustment[1]}%.`,
      },
      {
        id: "prof-change-cap-upper",
        key: "change_cap_upper",
        min: bounds.change_cap[0],
        max: bounds.change_cap[1],
        defaultVal: 5.0,
        errMsg: `Max annual increase (%) must be between ${bounds.change_cap[0]}% and ${bounds.change_cap[1]}%.`,
      },
      {
        id: "prof-change-cap-lower",
        key: "change_cap_lower",
        min: bounds.change_cap[0],
        max: bounds.change_cap[1],
        defaultVal: 2.5,
        errMsg: `Max annual decrease (%) must be between ${bounds.change_cap[0]}% and ${bounds.change_cap[1]}%.`,
      },
      {
        id: "prof-withdrawal-floor",
        key: "withdrawal_floor",
        min: bounds.withdrawal_floor[0],
        max: bounds.withdrawal_floor[1],
        defaultVal: 90,
        errMsg: `Spending floor (% of baseline) must be between ${bounds.withdrawal_floor[0]}% and ${bounds.withdrawal_floor[1]}%.`,
      },
    ];
    const guardrailVals = {};
    for (const spec of guardrailSpecs) {
      const el = document.getElementById(spec.id);
      const raw = String(el?.value ?? "").trim();
      const parsed = raw === "" ? NaN : Number(raw);
      const isValid = Number.isFinite(parsed) && parsed >= spec.min && parsed <= spec.max;
      if (el && !isControlInactive(el)) {
        if (!isValid) {
          return failField(el, spec.errMsg);
        }
        guardrailVals[spec.key] = parsed;
      } else if (isValid) {
        guardrailVals[spec.key] = parsed;
      } else {
        const savedRaw = WC.state.payload?.user_profile?.[spec.key];
        const savedNum = savedRaw === null || savedRaw === undefined ? NaN : Number(savedRaw);
        guardrailVals[spec.key] =
          Number.isFinite(savedNum) && savedNum >= spec.min && savedNum <= spec.max
            ? savedNum
            : spec.defaultVal;
      }
    }

    const [slipMin, slipMax] = bounds.slippage_rate_pct;
    const advFloatSpecs = [
      {
        id: "prof-slippage-rate",
        key: "slippage_rate_pct",
        min: slipMin,
        max: slipMax,
        defaultVal: 0.05,
        errMsg: `Trade transition cost must be between ${slipMin}% and ${slipMax.toFixed(1)}%.`,
      },
    ];
    const advVals = {};
    for (const spec of advFloatSpecs) {
      const el = document.getElementById(spec.id);
      if (!el) {
        advVals[spec.key] = WC.state.payload?.user_profile?.[spec.key] ?? spec.defaultVal;
        continue;
      }
      const raw = String(el.value ?? "").trim();
      const parsed = raw === "" ? NaN : Number(raw);
      if (!Number.isFinite(parsed) || parsed < spec.min || parsed > spec.max) {
        return failField(el, spec.errMsg);
      }
      advVals[spec.key] = parsed;
    }

    const [mcMin, mcMax] = bounds.mc_runs;
    const mcEl = document.getElementById("prof-mc-runs");
    let mcRunsVal = Number(WC.state.payload?.user_profile?.mc_runs ?? 250);
    if (mcEl) {
      const mcRaw = String(mcEl.value ?? "").trim();
      const mcParsed = mcRaw === "" ? NaN : Number(mcRaw);
      if (!Number.isInteger(mcParsed) || mcParsed < mcMin || mcParsed > mcMax) {
        return failField(mcEl, `Monte Carlo simulation paths must be a whole number between ${mcMin} and ${mcMax.toLocaleString("en-US")}.`);
      }
      mcRunsVal = mcParsed;
    }

    const sweepSelEl = document.getElementById("prof-defensive-sweep-select");
    const sweepCustomEl = document.getElementById("prof-defensive-sweep-custom");
    let defensiveSweepTicker = String(WC.state.payload?.user_profile?.defensive_sweep_ticker || WC.defaults?.()?.default_defensive_sweep_ticker || "BIL").trim().toUpperCase();
    if (sweepSelEl) {
      const selVal = String(sweepSelEl.value || "").trim();
      if (selVal === "__custom__") {
        const customSym = String(sweepCustomEl?.value ?? "").trim().toUpperCase();
        if (!customSym || WC.domain.isUnquotableSecurityIdentifier(customSym)) {
          return failField(sweepCustomEl, `Enter a valid ETF ticker symbol (1–${bounds.ticker_max_len} uppercase characters, not a CUSIP or internal ID).`);
        }
        defensiveSweepTicker = customSym;
      } else if (selVal) {
        defensiveSweepTicker = selVal.toUpperCase();
      }
    }

    const trackedEl = document.getElementById("prof-tracked-market-tickers");
    const rawTracked = String(trackedEl?.value ?? "").trim();
    if (rawTracked.length > bounds.tracked_tickers_max_len) {
      return failField(trackedEl, `Market strip tickers must be at most ${bounds.tracked_tickers_max_len} characters.`);
    }

    const intradaySelEl = document.getElementById("prof-intraday-poll-interval");
    const rawIntradayPoll = String(intradaySelEl?.value ?? WC.state.payload?.user_profile?.intraday_poll_interval ?? "1h").trim();
    const intradayPollInterval = ["15m", "1h", "Manual"].includes(rawIntradayPoll) ? rawIntradayPoll : "1h";

    const trendCheck = validateAndSyncActiveTrendCategoryIntoDraft(failField);
    if (!trendCheck.valid) return trendCheck;

    const readNonNegFloat = (id, savedKey, maxCap, errMsg) => {
      const el = document.getElementById(id);
      const savedFallback = Math.max(0, Number(WC.state.payload?.user_profile?.[savedKey] ?? 0));
      if (!el) return { ok: true, value: savedFallback };
      const raw = String(el.value ?? "").trim();
      const parsed = raw === "" ? 0 : Number(raw);
      if (!isControlInactive(el)) {
        if (!Number.isFinite(parsed) || parsed < 0 || parsed > maxCap) return { ok: false, el, errMsg };
        return { ok: true, value: parsed };
      }
      return { ok: true, value: Number.isFinite(parsed) && parsed >= 0 && parsed <= maxCap ? parsed : savedFallback };
    };

    const [jsMin, jsMax] = bounds.joint_paycheck_p1_share_pct;
    const jointShareEl = document.getElementById("prof-joint-pay-share");
    let jointShareVal = Number(WC.state.payload?.user_profile?.joint_paycheck_p1_share_pct ?? 50);
    if (jointShareEl) {
      const jsRaw = String(jointShareEl.value ?? "").trim();
      const jsNum = jsRaw === "" ? NaN : Number(jsRaw);
      const jsOk = Number.isFinite(jsNum) && jsNum >= jsMin && jsNum <= jsMax;
      if (!isControlInactive(jointShareEl)) {
        if (!jsOk) return failField(jointShareEl, `Person 1 share of joint paycheck deposits must be between ${jsMin}% and ${jsMax}%.`);
        jointShareVal = jsNum;
      } else if (jsOk) {
        jointShareVal = jsNum;
      }
    }

    const retSpendMode = document.getElementById("prof-retirement-spend-mode")?.value === "planned_budget" ? "planned_budget" : "match_current";
    const plannedSpendChk = readNonNegFloat("prof-planned-retirement-spend", "planned_retirement_spend", bounds.planned_retirement_spend_max, `Planned yearly retirement spending must be between 0 and $${bounds.planned_retirement_spend_max.toLocaleString("en-US")}.`);
    if (!plannedSpendChk.ok) return failField(plannedSpendChk.el, plannedSpendChk.errMsg);

    const rawBootThresh = Number(document.getElementById("prof-bootstrap-threshold")?.value ?? WC.state.payload?.user_profile?.bootstrap_threshold_months ?? 12);
    const bootstrapThresholdMonths = [0, 3, 6, 12].includes(rawBootThresh) ? rawBootThresh : 12;

    const startNetChk = readNonNegFloat("prof-starting-net-pay", "starting_net_pay_annual", bounds.starting_net_pay_annual_max, `Estimated net take-home pay must be between 0 and $${bounds.starting_net_pay_annual_max.toLocaleString("en-US")}.`);
    if (!startNetChk.ok) return failField(startNetChk.el, startNetChk.errMsg);
    const startTradChk = readNonNegFloat("prof-starting-trad-contrib", "starting_trad_contrib_annual", bounds.starting_trad_contrib_annual_max, `Estimated pre-tax 401(k) / IRA contributions must be between 0 and $${bounds.starting_trad_contrib_annual_max.toLocaleString("en-US")}.`);
    if (!startTradChk.ok) return failField(startTradChk.el, startTradChk.errMsg);
    const startRothChk = readNonNegFloat("prof-starting-roth-contrib", "starting_roth_hsa_contrib_annual", bounds.starting_roth_hsa_contrib_annual_max, `Estimated Roth / HSA contributions must be between 0 and $${bounds.starting_roth_hsa_contrib_annual_max.toLocaleString("en-US")}.`);
    if (!startRothChk.ok) return failField(startRothChk.el, startRothChk.errMsg);
    const startSpendChk = readNonNegFloat("prof-starting-spending", "starting_spending_annual", bounds.starting_spending_annual_max, `Estimated current yearly spending must be between 0 and $${bounds.starting_spending_annual_max.toLocaleString("en-US")}.`);
    if (!startSpendChk.ok) return failField(startSpendChk.el, startSpendChk.errMsg);

    const taxAndDedRes = validateAndReadTaxAndDeductionsFields({
      bounds,
      savedProfile: WC.state.payload?.user_profile || {},
      readFloatRange,
      readNonNegFloat,
      isControlInactive,
      failField,
    });
    if (!taxAndDedRes.ok) return taxAndDedRes.failResult;

    const payload = {
      person_1_name: rawP1Name,
      birth_year: p1BirthYear,
      retirement_age: retAgeVal,
      plan_end_age: endAgeVal,
      is_retired: p1Ret,
      ss_annual_fra: p1SsFraChk.value,
      ss_claim_age: p1SsAgeChk.value,
      pension_annual: p1PenChk.value,
      pension_start_age: p1PenStartVal,
      pension_end_age: p1PenEndVal,
      pension_has_cola: Boolean(document.getElementById("prof-pension-cola")?.checked),
      has_partner: hasPartner,
      person_2_name: rawP2Name || "Person 2",
      spouse_birth_year: hasPartner ? parsedP2BirthYear : (parsedP2BirthYear ?? savedSpouseBirthYear),
      spouse_retirement_age: spouseRetAgeVal,
      spouse_plan_end_age: spouseEndAgeVal,
      spouse_is_retired: p2Ret,
      joint_paycheck_p1_share_pct: jointShareVal,
      spouse_ss_annual_fra: p2SsFraChk.value,
      spouse_ss_claim_age: p2SsAgeChk.value,
      spouse_pension_annual: p2PenChk.value,
      spouse_pension_start_age: p2PenStartVal,
      spouse_pension_end_age: p2PenEndVal,
      spouse_pension_has_cola: Boolean(
        document.getElementById("prof-spouse-pension-cola")?.checked
      ),
      filing_status:
        document.getElementById("prof-filing-status")?.value || "married_filing_jointly",
      household_size: hhSizeChk.value,
      ...taxAndDedRes.fields,
      user_timezone: rawUserTz,
      retirement_planning_mode: planningModeVal,
      retirement_spend_mode: retSpendMode,
      planned_retirement_spend: plannedSpendChk.value,
      bootstrap_threshold_months: bootstrapThresholdMonths,
      starting_net_pay_annual: startNetChk.value,
      starting_trad_contrib_annual: startTradChk.value,
      starting_roth_hsa_contrib_annual: startRothChk.value,
      starting_spending_annual: startSpendChk.value,
      swr_target_pct: swrVal,
      inflation_rate: inflationRateDecimal,
      projection_dollars_mode:
        document.getElementById("prof-dollars-mode")?.value === "nominal" ? "nominal" : "real",
      retirement_return_basis:
        WC.state.payload?.user_profile?.retirement_return_basis || "auto",
      spending_policy: document.getElementById("prof-spending-policy")?.value || "fixed",
      swr_adjustment: guardrailVals.swr_adjustment,
      change_cap_upper: guardrailVals.change_cap_upper,
      change_cap_lower: guardrailVals.change_cap_lower,
      withdrawal_floor: guardrailVals.withdrawal_floor,
      mc_runs: mcRunsVal,
      slippage_rate_pct: advVals.slippage_rate_pct,
      defensive_sweep_ticker: defensiveSweepTicker,
      trend_strategy_overrides: JSON.parse(JSON.stringify(DRAFT_TREND_OVERRIDES || {})),
      tracked_market_tickers: rawTracked || "DIA, SPY, QQQ, ^IRX, ^TNX",
      intraday_poll_interval: intradayPollInterval,
    };

    clearProfileErrorBanner();
    return { valid: true, payload };
  }

  async function syncLocalRevisionAfterPatch(updatedProfile) {
    await WC.api.syncProfileState(updatedProfile, { refreshRevision: true });
  }

  function enqueueProfileTask(taskFn) {
    IN_FLIGHT_PATCH_COUNT += 1;
    const run = PROFILE_PATCH_CHAIN.then(taskFn, taskFn).finally(() => {
      IN_FLIGHT_PATCH_COUNT = Math.max(0, IN_FLIGHT_PATCH_COUNT - 1);
    });
    PROFILE_PATCH_CHAIN = run.catch(() => {});
    return run;
  }

  function enqueueProfileSave({ focusInvalid = false, forceSave = false } = {}) {
    return enqueueProfileTask(async () => {
      const profForm = document.getElementById("profile-form");
      if (!profForm) return false;
      const check = buildAndValidateProfilePayload(profForm, { focusInvalid });
      if (!check.valid || !check.payload) {
        HAS_UNCOMMITTED_INPUT = true;
        return false;
      }
      const payloadJson = JSON.stringify(check.payload);
      if (!forceSave && LAST_SAVED_PAYLOAD_JSON && payloadJson === LAST_SAVED_PAYLOAD_JSON) {
        HAS_UNCOMMITTED_INPUT = false;
        setProfileSaveBadge(
          PENDING_SETTINGS_RECALC ? "saved" : "muted",
          PENDING_SETTINGS_RECALC ? "Saved" : "Saved automatically"
        );
        return false;
      }

      const reqBody = { ...check.payload };
      let projectionChanged = true;
      if (LAST_SAVED_PAYLOAD_JSON) {
        try {
          const prevObj = JSON.parse(LAST_SAVED_PAYLOAD_JSON);
          const nextCmp = { ...check.payload };
          delete prevObj.intraday_poll_interval;
          delete nextCmp.intraday_poll_interval;
          projectionChanged = JSON.stringify(prevObj) !== JSON.stringify(nextCmp);
        } catch (_) {
          projectionChanged = true;
        }
      }
      if (LOADED_PROFILE_VERSION) {
        reqBody.expected_version = LOADED_PROFILE_VERSION;
      }
      setProfileSaveBadge("saving", "Saving…");
      try {
        const updated = await WC.api.request("/api/profile", {
          method: "PATCH",
          body: JSON.stringify(reqBody),
        });
        if (updated && updated.version) {
          LOADED_PROFILE_VERSION = Number(updated.version);
        }
        LAST_SAVED_PAYLOAD_JSON = payloadJson;
        HAS_UNCOMMITTED_INPUT = false;
        if (projectionChanged) {
          PENDING_SETTINGS_RECALC = true;
        }
        await syncLocalRevisionAfterPatch(updated);
        syncProfileFormDynamicState();
        setProfileSaveBadge("saved", "Saved");
        if (projectionChanged) {
          WC.api.scheduleIdleDashboardPrewarm?.();
        }
        return true;
      } catch (err) {
        const rawMsg = (err && (err.userMessage || err.message)) || String(err);
        const msg =
          err && err.status === 409
            ? `Profile was updated in another session (${rawMsg}). Click Refresh in the top bar to load the latest values.`
            : rawMsg;
        if (/sweep|eod|yahoo/i.test(rawMsg)) {
          const sweepSelEl = document.getElementById("prof-defensive-sweep-select");
          const sweepCustomEl = document.getElementById("prof-defensive-sweep-custom");
          const targetEl =
            sweepSelEl && sweepSelEl.value === "__custom__" ? sweepCustomEl : sweepSelEl;
          if (targetEl) {
            ensureDetailsAncestorsStayOpen(targetEl);
            syncFieldAriaInvalid(targetEl, true);
          }
          HAS_UNCOMMITTED_INPUT = true;
        }
        showProfileErrorBanner(msg);
        return false;
      }
    });
  }

  function patchProfileField(partialUpdates) {
    return enqueueProfileTask(async () => {
      const reqBody = { ...partialUpdates };
      if (LOADED_PROFILE_VERSION) {
        reqBody.expected_version = LOADED_PROFILE_VERSION;
      }
      const updated = await WC.api.request("/api/profile", {
        method: "PATCH",
        body: JSON.stringify(reqBody),
      });
      if (updated && updated.version) {
        LOADED_PROFILE_VERSION = Number(updated.version);
      }
      await syncLocalRevisionAfterPatch(updated);
      return updated;
    });
  }

  function resolveInitialBirthYear(yearVal, ageVal, fallbackAge, tzOverride) {
    const [schemaMinYr, schemaMaxYr] = WC.bounds.range("birth_year_schema");
    const [minAgeOff, maxAgeOff] = WC.bounds.range("age_offset_bounds");
    if (yearVal !== null && yearVal !== undefined && String(yearVal).trim() !== "") {
      const parsedYr = Number(yearVal);
      if (Number.isInteger(parsedYr) && parsedYr >= schemaMinYr && parsedYr <= schemaMaxYr) {
        return parsedYr;
      }
    }
    const nowYr = Number(WC.fmt.todayIsoLocal(tzOverride).slice(0, 4));
    const ageNum = Math.max(minAgeOff, Math.min(maxAgeOff, Number(ageVal ?? fallbackAge)));
    return nowYr - ageNum;
  }

  function populateInlineProfileForm(force = false) {
    const form = document.getElementById("profile-form");
    const state = WC.state.payload;
    if (!form || !state) return;
    if (HAS_UNCOMMITTED_INPUT && !force) return;

    const p = state.user_profile || {};
    const setVal = (id, v) => {
      const el = document.getElementById(id);
      if (el) {
        el.value = String(v ?? "");
        syncFieldAriaInvalid(el, false);
      }
    };
    const setChk = (id, v) => {
      const el = document.getElementById(id);
      if (el) {
        el.checked = Boolean(v);
        syncFieldAriaInvalid(el, false);
      }
    };

    const currentSlug = String(state?.datafiles?.active_slug || "my_household");
    if (
      force ||
      (LAST_STARTING_ESTIMATES_SLUG !== null && LAST_STARTING_ESTIMATES_SLUG !== currentSlug)
    ) {
      MANUAL_STARTING_ESTIMATES_OPEN = null;
      LAST_LIVE_BOOTSTRAP_ELIGIBLE = null;
    }
    LAST_STARTING_ESTIMATES_SLUG = currentSlug;

    const initialUserTz =
      p.profile_configured === false
        ? WC.fmt.detectBrowserTimezone()
        : String(
            p.user_timezone ||
              (WC.defaults ? WC.defaults()?.default_user_timezone : "") ||
              "America/New_York"
          ).trim();
    ensureUserTimezoneSelectOptions(initialUserTz);
    syncFieldAriaInvalid(document.getElementById("prof-user-timezone"), false);

    setVal("prof-p1-name", p.person_1_name || "Person 1");
    setVal(
      "prof-birth-year",
      resolveInitialBirthYear(p.birth_year, p.age, 48, initialUserTz)
    );
    setVal("prof-ret-age", p.retirement_age ?? 54);
    setVal("prof-is-retired", p.is_retired ? "true" : "false");
    setVal("prof-ss-fra", p.ss_annual_fra ?? 0);
    setVal("prof-ss-age", p.ss_claim_age ?? 67);
    setVal("prof-pension", p.pension_annual ?? 0);
    setVal("prof-pension-start", p.pension_start_age ?? 65);
    setVal("prof-pension-end", p.pension_end_age ?? 95);
    setChk("prof-pension-cola", Boolean(p.pension_has_cola));

    const effFiling = String(p.filing_status || "married_filing_jointly").trim().toLowerCase();
    const effHasPartner = WC.isJointPartnerActive(effFiling, Boolean(p.has_partner));
    setChk("prof-has-partner", effHasPartner);
    setVal("prof-p2-name", p.person_2_name || "Person 2");
    setVal(
      "prof-spouse-birth-year",
      resolveInitialBirthYear(
        p.spouse_birth_year,
        p.spouse_age ?? p.age,
        46,
        initialUserTz
      )
    );
    setVal("prof-spouse-ret-age", p.spouse_retirement_age ?? p.retirement_age ?? 54);
    setVal("prof-spouse-end-age", p.spouse_plan_end_age ?? p.plan_end_age ?? 95);
    setVal("prof-spouse-is-retired", p.spouse_is_retired ? "true" : "false");
    setVal("prof-joint-pay-share", p.joint_paycheck_p1_share_pct ?? 50);
    setVal("prof-spouse-ss-fra", p.spouse_ss_annual_fra ?? 0);
    setVal("prof-spouse-ss-age", p.spouse_ss_claim_age ?? 67);
    setVal("prof-spouse-pension", p.spouse_pension_annual ?? 0);
    setVal("prof-spouse-pension-start", p.spouse_pension_start_age ?? 65);
    setVal("prof-spouse-pension-end", p.spouse_pension_end_age ?? 95);
    setChk("prof-spouse-pension-cola", Boolean(p.spouse_pension_has_cola));

    setVal("prof-filing-status", effFiling);
    setVal("prof-household-size", p.household_size ?? (effHasPartner ? 2 : 1));
    setVal("prof-end-age", p.plan_end_age ?? 95);
    populateTaxAndDeductionsFields({ p, setVal, setChk });
    const rawPlanModePop = String(p.retirement_planning_mode || "fixed_both")
      .trim()
      .toLowerCase();
    setVal(
      "prof-retirement-planning-mode",
      ["fixed_both", "solve_age", "solve_spend"].includes(rawPlanModePop)
        ? rawPlanModePop
        : "fixed_both"
    );
    setVal(
      "prof-retirement-spend-mode",
      p.retirement_spend_mode === "planned_budget" ? "planned_budget" : "match_current"
    );
    setVal("prof-planned-retirement-spend", p.planned_retirement_spend ?? 0);
    setVal("prof-bootstrap-threshold", p.bootstrap_threshold_months ?? 12);
    setVal("prof-starting-net-pay", p.starting_net_pay_annual ?? 0);
    setVal("prof-starting-trad-contrib", p.starting_trad_contrib_annual ?? 0);
    setVal("prof-starting-roth-contrib", p.starting_roth_hsa_contrib_annual ?? 0);
    setVal("prof-starting-spending", p.starting_spending_annual ?? 0);
    setVal("prof-swr", p.swr_target_pct ?? 4.0);
    setVal("prof-inflation-rate", Number(((p.inflation_rate ?? 0.025) * 100).toFixed(1)));
    setVal(
      "prof-dollars-mode",
      p.projection_dollars_mode === "nominal" ? "nominal" : "real"
    );
    const rawPolicy = String(p.spending_policy || "fixed").trim().toLowerCase();
    const normPolicy =
      rawPolicy === "dynamic" || rawPolicy === "guardrails" || rawPolicy === "dynamic_guardrails"
        ? "dynamic"
        : "fixed";
    setVal("prof-spending-policy", normPolicy);
    setVal("prof-swr-adjustment", p.swr_adjustment ?? 50);
    setVal("prof-change-cap-upper", p.change_cap_upper ?? 5.0);
    setVal("prof-change-cap-lower", p.change_cap_lower ?? 2.5);
    setVal("prof-withdrawal-floor", p.withdrawal_floor ?? 90);
    const defProf = (WC.defaults ? WC.defaults() : {})?.default_user_profile || {};
    syncSettingsLiveDerivedPanels(state);
    const fi = state.plan_assumptions?.fixed_income_sleeves;
    const fiSummaryEl = document.getElementById("settings-fixed-income-summary");
    const fiNoteEl = document.getElementById("settings-fixed-income-derived-note");
    if (fi) {
      const fiSummaryText =
        `Derived from market history: taxable bond interest ${Number(
          fi.bond_nominal_yield_pct
        ).toFixed(2)}% (${fi.bond_yield_ticker || "^TNX"}) · taxable cash interest ${Number(
          fi.cash_nominal_yield_pct
        ).toFixed(2)}% (${fi.cash_yield_ticker || "^IRX"}) · ${
          fi.bond_ticker || "BND"
        } ${Number(fi.bond_real_return_pct).toFixed(1)}% real (${Number(
          fi.bond_volatility_pct
        ).toFixed(1)}% σ) · ${fi.cash_ticker || "BIL"} ${Number(
          fi.cash_real_return_pct
        ).toFixed(1)}% real (${Number(fi.cash_volatility_pct).toFixed(1)}% σ).`;
      if (fiSummaryEl) fiSummaryEl.textContent = fiSummaryText;
      if (fiNoteEl) fiNoteEl.textContent = fiSummaryText;
    } else {
      const pendingFiText =
        "Download closing market prices to calculate historical Treasury yield and bond/cash return assumptions.";
      if (fiSummaryEl) fiSummaryEl.textContent = pendingFiText;
      if (fiNoteEl) fiNoteEl.textContent = pendingFiText;
    }
    setVal("prof-mc-runs", p.mc_runs ?? defProf.mc_runs ?? 250);
    setVal("prof-slippage-rate", p.slippage_rate_pct ?? defProf.slippage_rate_pct ?? 0.05);
    const rtDefs = WC.defaults ? WC.defaults() : {};
    const builtinSweeps = Array.isArray(rtDefs?.builtin_defensive_sweep_tickers)
      ? rtDefs.builtin_defensive_sweep_tickers.map((s) => String(s).trim().toUpperCase())
      : ["BIL", "SHV", "TFLO", "SHY", "CASH"];
    const defaultSweep = String(
      rtDefs?.default_defensive_sweep_ticker || defProf.defensive_sweep_ticker || "BIL"
    )
      .trim()
      .toUpperCase();
    const activeSweep = String(p.defensive_sweep_ticker || defaultSweep).trim().toUpperCase();
    const sweepSelEl = document.getElementById("prof-defensive-sweep-select");
    const sweepCustomEl = document.getElementById("prof-defensive-sweep-custom");
    if (sweepSelEl) {
      if (builtinSweeps.includes(activeSweep)) {
        sweepSelEl.value = activeSweep;
        syncFieldAriaInvalid(sweepSelEl, false);
        if (sweepCustomEl) {
          sweepCustomEl.value = "";
          syncFieldAriaInvalid(sweepCustomEl, false);
        }
      } else {
        sweepSelEl.value = "__custom__";
        syncFieldAriaInvalid(sweepSelEl, false);
        if (sweepCustomEl) {
          sweepCustomEl.value = activeSweep;
          syncFieldAriaInvalid(sweepCustomEl, false);
        }
      }
    }
    setVal(
      "prof-tracked-market-tickers",
      p.tracked_market_tickers || defProf.tracked_market_tickers || "DIA, SPY, QQQ, ^IRX, ^TNX"
    );
    const rawIntradayCfg = String(
      p.intraday_poll_interval || defProf.intraday_poll_interval || "1h"
    ).trim();
    setVal(
      "prof-intraday-poll-interval",
      ["15m", "1h", "Manual"].includes(rawIntradayCfg) ? rawIntradayCfg : "1h"
    );

    DRAFT_TREND_OVERRIDES =
      p.trend_strategy_overrides && typeof p.trend_strategy_overrides === "object"
        ? JSON.parse(JSON.stringify(p.trend_strategy_overrides))
        : {};
    populateTrendCategoryInputs(ACTIVE_TREND_CATEGORY);

    const mktSel = document.getElementById("market-poll-select");
    if (mktSel) {
      const rawMkt = String(p.market_poll_interval || "Daily").trim().toLowerCase();
      mktSel.value = rawMkt === "manual" || rawMkt === "disabled" ? "Manual" : "Daily";
    }
    const projSel = document.getElementById("projection-poll-select");
    if (projSel && p.projection_poll_interval) projSel.value = p.projection_poll_interval;
    const timeInput = document.getElementById("daily-update-time-input");
    if (timeInput && p.daily_update_time) timeInput.value = p.daily_update_time;
    setChk("prof-enable-simplefin", Boolean(p.enable_simplefin));
    syncUpdateScheduleDynamicState();
    syncExternalSourcesDynamicState();

    HAS_UNCOMMITTED_INPUT = false;
    LOADED_PROFILE_VERSION = p.version ? Number(p.version) : null;
    syncProfileFormDynamicState();
    clearProfileErrorBanner();
    const initialSnap = buildAndValidateProfilePayload(form, { focusInvalid: false });
    if (initialSnap.valid && initialSnap.payload) {
      const savedBasePayload =
        p.profile_configured === false && p.user_timezone
          ? { ...initialSnap.payload, user_timezone: String(p.user_timezone) }
          : initialSnap.payload;
      LAST_SAVED_PAYLOAD_JSON = JSON.stringify(savedBasePayload);
    }
    setProfileSaveBadge(
      PENDING_SETTINGS_RECALC ? "saved" : "muted",
      WC.isStaticDemo?.()
        ? "Read-only in demo"
        : PENDING_SETTINGS_RECALC
        ? "Saved"
        : "Saved automatically"
    );
    applyStaticDemoSettingsLock();
  }

  function syncUpdateScheduleDynamicState() {
    const mktSel = document.getElementById("market-poll-select");
    const timeWrap = document.getElementById("daily-update-time-wrap");
    const timeInput = document.getElementById("daily-update-time-input");
    const timeHint = document.getElementById("daily-update-time-hint");
    const isManual = Boolean(mktSel && mktSel.value !== "Daily");
    setWrapperInactiveState(timeWrap, isManual, [timeInput]);
    if (timeHint) {
      timeHint.textContent = isManual
        ? "Inactive — select 'Automatic daily after market close' under Refresh prices to schedule a daily update time."
        : "Runs at this time in your household time zone once NYSE daily closing prices have settled (4:20 PM ET, or 1:20 PM ET on early-close days).";
      timeHint.hidden = false;
    }
    applyStaticDemoSettingsLock();
  }

  function syncExternalSourcesDynamicState() {
    const sfEl = document.getElementById("prof-enable-simplefin");
    const extFlags = WC.ui.getExternalSourceSettings();
    const sfOn = sfEl ? Boolean(sfEl.checked) : extFlags.simplefinEnabled;

    const sfSettingsBtn = document.getElementById("btn-settings-simplefin");
    const sfSettingsHint = document.getElementById("settings-simplefin-disabled-hint");
    const sfStatusHint = document.getElementById("settings-simplefin-status-hint");
    if (sfSettingsBtn) sfSettingsBtn.disabled = !sfOn;
    if (sfSettingsHint) sfSettingsHint.hidden = sfOn;
    if (sfStatusHint) {
      if (!sfOn) {
        sfStatusHint.hidden = true;
        sfStatusHint.textContent = "";
      } else {
        const hasCreds = Boolean(WC.state.payload?.user_profile?.has_simplefin_credentials);
        const accts = WC.state.payload?.widgets?.account_registers?.accounts;
        const mappedCount = Array.isArray(accts)
          ? accts.filter((a) => a && !a.is_closed && String(a.simplefin_account_id || "").trim()).length
          : 0;
        sfStatusHint.textContent = !hasCreds
          ? "Not connected yet — click Configure SimpleFIN bank sync… to paste your setup token and map accounts."
          : mappedCount === 0
            ? "Token saved — click Configure SimpleFIN bank sync… to map at least one account so Refresh can pull entries."
            : `Connected (${mappedCount} mapped account${mappedCount === 1 ? "" : "s"}) — press Refresh in the top bar anytime or use your daily schedule to pull new activity.`;
        sfStatusHint.hidden = false;
      }
    }

    const sfImportBtn = document.getElementById("btn-import-pull-simplefin");
    const sfImportHint = document.getElementById("import-simplefin-disabled-hint");
    if (sfImportBtn) sfImportBtn.disabled = !sfOn;
    if (sfImportHint) sfImportHint.hidden = sfOn;
    applyStaticDemoSettingsLock();
  }

  function renderSettingsDatafileStrip() {
    const sel = document.getElementById("settings-datafile-select");
    const statsEl = document.getElementById("settings-datafile-stats-hint");
    const delBtn = document.getElementById("btn-datafile-delete");
    const df = WC.state.payload?.datafiles || {};
    const files = Array.isArray(df.files) ? df.files : [];
    const activeSlug = String(df.active_slug || "my_household");
    const activeName = String(df.active_display_name || "My Household");

    WC.ui.populateDatafileSelectOptions(sel, files, activeSlug, activeName);

    if (statsEl) {
      const activeEntry = files.find((f) => String(f.slug) === activeSlug);
      if (activeEntry) {
        const accts = Number(activeEntry.account_count || 0);
        const txs = Number(activeEntry.transaction_count || 0);
        statsEl.textContent = `${accts} account${accts === 1 ? "" : "s"} · ${txs.toLocaleString(
          "en-US"
        )} register ${txs === 1 ? "entry" : "entries"} (${files.length} total ${
          files.length === 1 ? "file" : "files"
        })`;
      } else {
        statsEl.textContent = "";
      }
    }

    if (delBtn) {
      delBtn.disabled = files.length === 0;
    }
  }

  function renderSettingsCategoriesCard() {
    const tbody = document.getElementById("settings-categories-tbody");
    const state = WC.state.payload;
    if (!tbody || !state) return;
    const errBox = document.getElementById("settings-categories-error");
    if (errBox) {
      errBox.hidden = true;
      errBox.textContent = "";
    }
    const cats = state?.widgets?.cash_flow_run_rate?.category_summary || [];
    tbody.innerHTML = renderUnifiedCategoryRowsHtml(cats, "settings");
    if (typeof WC.ui.renderSystemCategoryReferenceSection === "function") {
      WC.ui.renderSystemCategoryReferenceSection(cats, "settings");
    }
    if (typeof WC.ui.renderPayeeRulesSection === "function") {
      WC.ui.renderPayeeRulesSection("settings");
    }
    applyStaticDemoSettingsLock();
  }

  function hasInvalidSettingsInputs() {
    const f = document.getElementById("profile-form");
    return Boolean(f && f.querySelector('[aria-invalid="true"]'));
  }

  async function flushPendingSaveOnly() {
    if (typeof WC.ui.flushDirtySettingsCategoryRows === "function") {
      const catOk = await WC.ui.flushDirtySettingsCategoryRows("settings-categories-error");
      if (catOk === false) return false;
    }
    if (HAS_UNCOMMITTED_INPUT) {
      const savedOk = await enqueueProfileSave({ focusInvalid: true });
      if (savedOk === false && (HAS_UNCOMMITTED_INPUT || hasInvalidSettingsInputs())) {
        return false;
      }
    } else {
      await PROFILE_PATCH_CHAIN;
      if (hasInvalidSettingsInputs()) return false;
    }
    return true;
  }

  async function flushPendingAndRecalculate(nextTabId = "") {
    const ok = await flushPendingSaveOnly();
    if (ok === false) return false;
    if (PENDING_SETTINGS_RECALC) {
      PENDING_SETTINGS_RECALC = false;
      await withGlobalBusy("Updating portfolios and projections…", async () => {
        await WC.api.refreshDashboard({ resetDirtyForms: true, includeProjections: nextTabId === "projections" });
      });
      return true;
    }
    return true;
  }

  function shouldDeferBackgroundRefresh() {
    return Boolean(HAS_UNCOMMITTED_INPUT || PENDING_SETTINGS_RECALC || IN_FLIGHT_PATCH_COUNT > 0);
  }

  function needsExitFlush() {
    const dirtyCats =
      typeof WC.ui.hasDirtySettingsCategoryRows === "function" &&
      WC.ui.hasDirtySettingsCategoryRows();
    return Boolean(
      HAS_UNCOMMITTED_INPUT || PENDING_SETTINGS_RECALC || IN_FLIGHT_PATCH_COUNT > 0 || dirtyCats
    );
  }

  function init() {
    const mktSel = document.getElementById("market-poll-select");
    mktSel?.addEventListener(
      "change",
      runUiAsync(async () => {
        syncUpdateScheduleDynamicState();
        await patchProfileField({ market_poll_interval: mktSel.value });
      })
    );

    const projSel = document.getElementById("projection-poll-select");
    projSel?.addEventListener(
      "change",
      runUiAsync(async () => {
        await patchProfileField({ projection_poll_interval: projSel.value });
      })
    );

    const timeInput = document.getElementById("daily-update-time-input");
    timeInput?.addEventListener(
      "change",
      runUiAsync(async () => {
        await patchProfileField({ daily_update_time: timeInput.value });
      })
    );

    const sfSwitch = document.getElementById("prof-enable-simplefin");
    sfSwitch?.addEventListener(
      "change",
      runUiAsync(async () => {
        syncExternalSourcesDynamicState();
        try {
          await patchProfileField({ enable_simplefin: Boolean(sfSwitch.checked) });
        } catch (err) {
          sfSwitch.checked = !sfSwitch.checked;
          syncExternalSourcesDynamicState();
          throw err;
        }
      })
    );

    document.getElementById("btn-download-and-update-all")?.addEventListener(
      "click",
      runUiAsync(async () => {
        if ((await flushPendingSaveOnly()) === false) return;
        await withGlobalBusy("Downloading market data and updating all calculations…", async () => {
          const res = await WC.api.request("/api/market-data/refresh", { method: "POST" });
          await WC.api.request("/api/portfolio/refresh", { method: "POST" });
          PENDING_SETTINGS_RECALC = false;
          await WC.api.refreshDashboard({ resetDirtyForms: true });
          WC.ui.notifyMarketRefreshResult(
            res,
            "Downloaded market data, refreshed metadata, and updated all calculations."
          );
        });
      })
    );

    document.getElementById("btn-reset-trend-defaults")?.addEventListener(
      "click",
      runUiAsync(async () => {
        DRAFT_TREND_OVERRIDES = {};
        const slipEl = document.getElementById("prof-slippage-rate");
        if (slipEl) slipEl.value = "0.05";
        populateTrendCategoryInputs(ACTIVE_TREND_CATEGORY);
        HAS_UNCOMMITTED_INPUT = true;
        await enqueueProfileSave({ focusInvalid: true, forceSave: true });
        showNotice("Reset trend-following windows, stops, weights, and slippage to defaults.", false);
      })
    );

    document.getElementById("settings-datafile-select")?.addEventListener(
      "change",
      runUiAsync(async (e) => {
        if (WC.state.busyDepth > 0) return;
        const prevSlug = String(
          WC.state.payload?.datafiles?.active_slug || WC.state.datafileSlug || ""
        );
        try {
          const switched = await switchActiveDatafileBySlug(e.target.value);
          if (switched === false && e.target && prevSlug) {
            e.target.value = prevSlug;
          }
        } catch (err) {
          if (e.target && prevSlug) {
            e.target.value = prevSlug;
          }
          throw err;
        }
      })
    );

    function openDatafileManageModal(mode, options = {}) {
      const dialog = document.getElementById("datafile-manage-dialog");
      const titleEl = document.getElementById("datafile-manage-title");
      const hintEl = document.getElementById("datafile-manage-hint");
      const modeInp = document.getElementById("datafile-manage-mode");
      const slugInp = document.getElementById("datafile-manage-slug");
      const nameInp = document.getElementById("datafile-manage-name-input");
      const submitBtn = document.getElementById("btn-submit-datafile-manage");
      if (!dialog || !modeInp || !nameInp) return;

      const df = WC.state.payload?.datafiles || {};
      const activeSlug = String(df.active_slug || "my_household");
      const activeName = String(df.active_display_name || "My Household");

      PENDING_WHATIF_SAVE_HANDLER = mode === "whatif_save" ? options.onSaveWhatIf || null : null;
      modeInp.value = mode;
      if (slugInp) slugInp.value = activeSlug;
      dialog.querySelectorAll("[data-dialog-error]").forEach((b) => {
        b.hidden = true;
        b.textContent = "";
      });

      if (mode === "whatif_save") {
        if (titleEl) titleEl.textContent = "Save What-If Scenario as New Data File";
        if (hintEl) {
          hintEl.textContent = `Creates a separate local SQLite copy of "${activeName}" with these What-If changes applied while leaving "${activeName}" untouched.`;
        }
        nameInp.value = String(options.suggestedName || `${activeName} What-If`).slice(0, 80);
        if (submitBtn) submitBtn.textContent = "Save scenario data file";
      } else if (mode === "duplicate") {
        if (titleEl) titleEl.textContent = "Duplicate Active Data File";
        if (hintEl) {
          hintEl.textContent = `Creates a complete copy of "${activeName}" so you can test scenarios without altering your original file.`;
        }
        nameInp.value = `${activeName} Copy`.slice(0, 80);
        if (submitBtn) submitBtn.textContent = "Duplicate data file";
      } else if (mode === "rename") {
        if (titleEl) titleEl.textContent = "Rename Data File";
        if (hintEl) {
          hintEl.textContent = `Choose a new display name for "${activeName}".`;
        }
        nameInp.value = activeName;
        if (submitBtn) submitBtn.textContent = "Save name";
      } else {
        const files = Array.isArray(df.files) ? df.files : [];
        const activeEntry = files.find((f) => String(f?.slug || "") === activeSlug);
        const isDemoActive = Boolean(activeEntry?.is_demo || df.is_demo);
        if (titleEl) titleEl.textContent = "New Household Data File";
        if (hintEl) {
          hintEl.textContent = isDemoActive
            ? "Creates a blank local SQLite household file with default Profile settings and your downloaded closing market quotes (Demo household settings are not copied)—switch between files anytime in the top App Bar."
            : "Creates an isolated local SQLite household file that carries over your current Profile settings and closing market quotes while keeping SimpleFIN and snapshot sync separate—switch between files anytime in the top App Bar.";
        }
        nameInp.value = "";
        if (submitBtn) submitBtn.textContent = "Create data file";
      }
      if (!dialog.open) {
        dialog.showModal();
      }
    }
    WC.ui.openDatafileManageModal = openDatafileManageModal;

    document.getElementById("btn-datafile-new")?.addEventListener("click", () => {
      openDatafileManageModal("create");
    });

    document.getElementById("btn-datafile-duplicate")?.addEventListener("click", () => {
      openDatafileManageModal("duplicate");
    });

    document.getElementById("btn-datafile-rename")?.addEventListener("click", () => {
      openDatafileManageModal("rename");
    });

    document.getElementById("btn-datafile-delete")?.addEventListener(
      "click",
      runUiAsync(async () => {
        const df = WC.state.payload?.datafiles || {};
        const files = Array.isArray(df.files) ? df.files : [];
        if (files.length === 0) return;
        const isSoleFile = files.length === 1;
        const activeSlug = String(df.active_slug || "");
        const activeName = String(df.active_display_name || activeSlug);
        if (!activeSlug) return;
        const selEl = document.getElementById("settings-datafile-select");
        if (selEl && selEl.value && String(selEl.value) !== activeSlug) {
          selEl.value = activeSlug;
          showNotice(
            "Selection was out of sync with the active data file; reverted selection without deleting.",
            true
          );
          return;
        }
        const confirmed = await confirmDestructiveAction({
          title: `Delete data file "${activeName}"?`,
          message: isSoleFile
            ? `Permanently delete the local SQLite data file "${activeName}" and all accounts and entries inside it? Because this is your only data file, Ebenezer Money will reset to a brand-new empty "My Household" file and re-open the Welcome Wizard.`
            : `Permanently delete the local SQLite data file "${activeName}" and all accounts and entries inside it? Your other ${
                files.length - 1
              } data ${files.length - 1 === 1 ? "file remains" : "files remain"} untouched.`,
          confirmLabel: isSoleFile ? "Delete & reset" : "Delete data file",
        });
        if (!confirmed) return;
        let resetToDefault = false;
        await withGlobalBusy(`Deleting data file "${activeName}"…`, async () => {
          HAS_UNCOMMITTED_INPUT = false;
          const delResp = await WC.api.request(
            `/api/datafiles/${encodeURIComponent(activeSlug)}`,
            { method: "DELETE" }
          );
          resetToDefault = Boolean(delResp && delResp.reset_to_default);
          WC.ui.resetLoadedDatafileUiState();
          await WC.api.refreshDashboard({ resetDirtyForms: true });
        });
        if (resetToDefault) {
          if (typeof WC.ui.openWelcomeWizard === "function") {
            WC.ui.openWelcomeWizard(1, { resetDraft: true });
          }
          showNotice(
            `Deleted "${activeName}" and reset to a new empty "My Household" data file.`,
            false
          );
        } else {
          showNotice(`Deleted data file "${activeName}".`, false);
        }
      })
    );

    const datafileManageForm = document.getElementById("datafile-manage-form");
    if (datafileManageForm) {
      datafileManageForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        const mode = String(document.getElementById("datafile-manage-mode")?.value || "create");
        const srcSlug = String(document.getElementById("datafile-manage-slug")?.value || "");
        const rawName = String(
          document.getElementById("datafile-manage-name-input")?.value || ""
        ).trim();
        if (!rawName) {
          showFormError(datafileManageForm, "Enter a name for the data file.");
          return;
        }
        if (mode === "whatif_save" && typeof PENDING_WHATIF_SAVE_HANDLER === "function") {
          const handler = PENDING_WHATIF_SAVE_HANDLER;
          try {
            if ((await flushPendingSaveOnly()) === false) {
              closeFormDialog(datafileManageForm);
              return;
            }
            await withGlobalBusy(`Saving "${rawName}"…`, async () => {
              await handler(rawName, datafileManageForm);
              PENDING_WHATIF_SAVE_HANDLER = null;
              closeFormDialog(datafileManageForm);
              WC.ui.resetLoadedDatafileUiState();
              await WC.api.refreshDashboard({ resetDirtyForms: true });
            });
          } catch (err) {
            showFormError(
              datafileManageForm,
              (err && (err.userMessage || err.message)) || String(err)
            );
          }
          return;
        }
        try {
          if (mode !== "rename" && (await flushPendingSaveOnly()) === false) {
            closeFormDialog(datafileManageForm);
            return;
          }
          await withGlobalBusy(
            mode === "duplicate"
              ? "Duplicating data file…"
              : mode === "rename"
              ? "Renaming data file…"
              : "Creating new data file…",
            async () => {
              if (mode === "duplicate") {
                await WC.api.request("/api/datafiles/duplicate", {
                  method: "POST",
                  body: JSON.stringify({
                    source_slug: srcSlug,
                    new_display_name: rawName,
                    switch_to: true,
                  }),
                });
              } else if (mode === "rename") {
                await WC.api.request(`/api/datafiles/${encodeURIComponent(srcSlug)}`, {
                  method: "PATCH",
                  body: JSON.stringify({ display_name: rawName }),
                });
              } else {
                await WC.api.request("/api/datafiles", {
                  method: "POST",
                  body: JSON.stringify({ display_name: rawName, switch_to: true }),
                });
              }
              closeFormDialog(datafileManageForm);
              if (mode !== "rename") {
                WC.ui.resetLoadedDatafileUiState();
              } else {
                PENDING_SETTINGS_RECALC = false;
              }
              await WC.api.refreshDashboard({ resetDirtyForms: true });
              showNotice(
                mode === "duplicate"
                  ? `Created duplicate data file "${rawName}".`
                  : mode === "rename"
                  ? `Renamed data file to "${rawName}".`
                  : `Created and switched to "${rawName}".`,
                false
              );
            }
          );
        } catch (err) {
          showFormError(datafileManageForm, (err && (err.userMessage || err.message)) || String(err));
        }
      });
    }

    document.getElementById("btn-settings-program-import")?.addEventListener("click", () => {
      openAppDialog("program-migration-dialog");
    });

    document.getElementById("btn-settings-simplefin")?.addEventListener("click", () => {
      openAppDialog("simplefin-dialog");
      const sfInp = document.getElementById("simplefin-token");
      if (sfInp && typeof sfInp.focus === "function") sfInp.focus();
    });

    document
      .getElementById("btn-settings-consolidate-categories")
      ?.addEventListener("click", runUiAsync(openCategoryConsolidateDialog));

    document.getElementById("btn-load-demo-data")?.addEventListener(
      "click",
      runUiAsync(openSamplePickerDialog)
    );

    document.getElementById("btn-export-backup-json")?.addEventListener(
      "click",
      runUiAsync(async () => {
        if ((await flushPendingSaveOnly()) === false) return;
        await withGlobalBusy("Exporting backup…", async () => {
          const exported = await WC.api.request("/api/backup/export");
          const slug = String(WC.state.payload?.datafiles?.active_slug || "my_household");
          const fname =
            slug === "my_household" ? "ebenezer_backup.json" : `${slug}_ebenezer_backup.json`;
          triggerJsonDownload(fname, exported);
        });
      })
    );

    document.getElementById("btn-settings-export-transactions-csv")?.addEventListener(
      "click",
      runUiAsync(async () => {
        if ((await flushPendingSaveOnly()) === false) return;
        await withGlobalBusy("Exporting transactions CSV…", async () => {
          const slug = String(WC.state.payload?.datafiles?.active_slug || "my_household");
          const fname =
            slug === "my_household"
              ? "ebenezer_transactions.csv"
              : `${slug}_transactions.csv`;
          await WC.api.downloadCsv("/api/export/transactions.csv", fname);
        });
        showNotice("Exported transactions CSV.", false);
      })
    );

    document.getElementById("btn-settings-export-holdings-csv")?.addEventListener(
      "click",
      runUiAsync(async () => {
        if ((await flushPendingSaveOnly()) === false) return;
        await withGlobalBusy("Exporting holdings CSV…", async () => {
          const slug = String(WC.state.payload?.datafiles?.active_slug || "my_household");
          const fname =
            slug === "my_household"
              ? "ebenezer_holdings.csv"
              : `${slug}_holdings.csv`;
          await WC.api.downloadCsv("/api/export/positions.csv", fname);
        });
        showNotice("Exported holdings CSV.", false);
      })
    );

    document.getElementById("btn-copy-exit-converter-prompt")?.addEventListener(
      "click",
      runUiAsync(async () => {
        let promptText = String(
          WC.defaults?.()?.zero_pii_exit_prompt ||
            WC.state.runtimeConfig?.defaults?.zero_pii_exit_prompt ||
            ""
        ).trim();
        if (!promptText) {
          const rc = await WC.api.fetchJson("/api/runtime-config");
          promptText = String(
            rc?.defaults?.zero_pii_exit_prompt || rc?.zero_pii_exit_prompt || ""
          ).trim();
        }
        if (!promptText) {
          showNotice("Zero-data exit converter prompt is unavailable.", true);
          return;
        }
        const copied =
          typeof WC.ui.copyTextWithFallback === "function"
            ? await WC.ui.copyTextWithFallback(promptText)
            : false;
        if (copied) {
          showNotice("Copied zero-data exit converter prompt—paste into an AI chat and set Target format at the top.", false);
        } else {
          showNotice("Unable to access clipboard in this browser.", true);
        }
      })
    );

    WC.ui.flushSettingsBeforeDatafileOpen = flushPendingSaveOnly;

    const dbImportInput = document.getElementById("datafile-db-import-input");
    dbImportInput?.addEventListener(
      "change",
      runUiAsync(async () => {
        const f = dbImportInput.files && dbImportInput.files[0];
        if (!f) return;
        try {
          await WC.ui.openEbenezerDataOrBackupFile?.(f, { allowJsonBackup: false });
        } finally {
          dbImportInput.value = "";
        }
      })
    );

    const jsonImportInput = document.getElementById("backup-json-import-input");
    jsonImportInput?.addEventListener("change", async () => {
      const f = jsonImportInput.files && jsonImportInput.files[0];
      if (!f) return;
      try {
        if ((await flushPendingSaveOnly()) === false) return;
        let preview = null;
        await withGlobalBusy("Inspecting JSON import file…", async () => {
          const previewFd = new FormData();
          previewFd.append("file", f, f.name || "backup.json");
          preview = await WC.api.request("/api/backup/preview-import", {
            method: "POST",
            body: previewFd,
          });
        });
        if (
          preview &&
          preview.requires_account_selection &&
          typeof WC.modals?.openArchivePreviewDialog === "function"
        ) {
          WC.modals.openArchivePreviewDialog(f, preview);
        } else {
          const activeName = String(
            WC.state.payload?.datafiles?.active_display_name || "My Household"
          );
          const confirmed = await confirmDestructiveAction({
            title: `Restore backup into "${activeName}"?`,
            message: `Replace the contents of "${activeName}" with "${f.name || "backup.json"}"? Existing accounts, register entries, and settings in "${activeName}" will be overwritten.`,
            confirmLabel: "Restore backup",
          });
          if (!confirmed) return;
          await withGlobalBusy("Restoring JSON backup…", async () => {
            const importFd = new FormData();
            importFd.append("file", f, f.name || "backup.json");
            const res = await WC.api.request("/api/backup/import", {
              method: "POST",
              body: importFd,
            });
            WC.ui.resetLoadedDatafileUiState();
            await WC.api.refreshDashboard({ resetDirtyForms: true });
            const rc = (res && res.row_counts) || {};
            const acctCnt = Number(rc.accounts ?? 0);
            const txCnt = Number(rc.transactions ?? 0);
            showNotice(
              acctCnt > 0
                ? `Imported ${acctCnt} accounts and ${txCnt.toLocaleString("en-US")} register entries.`
                : "Imported JSON backup cleanly.",
              false
            );
          });
        }
      } catch (err) {
        const errMsg = `Backup or archive (.json) import failed: ${err.userMessage || err.message}`;
        if (err && err.payload && err.payload.diagnostic_report) {
          openAppDialog("program-migration-dialog");
          const migForm = document.getElementById("program-migration-form");
          if (migForm) {
            showFormError(migForm, errMsg);
            WC.ui.populateImportDiagnosticAccordion(
              migForm,
              err.payload.diagnostic_report,
              err.payload.support_email
            );
          }
        } else {
          showNotice(errMsg, true);
        }
      } finally {
        jsonImportInput.value = "";
      }
    });

    const settingsCatAddForm = document.getElementById("settings-category-add-form");
    if (settingsCatAddForm) {
      settingsCatAddForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (WC.state.busyDepth > 0) return;
        await handleAddCategoryFormSubmit(settingsCatAddForm, "settings-categories-error");
      });
    }

    const settingsCatCard = document.getElementById("spending-categories-settings-card");
    if (settingsCatCard) {
      bindCategoryTableRowActions(settingsCatCard, "settings-categories-error");
    }

    const settingsPayeeAcc = document.getElementById("settings-payee-rules-accordion");
    if (settingsPayeeAcc && typeof WC.ui.bindPayeeRulesSectionActions === "function") {
      WC.ui.bindPayeeRulesSectionActions(settingsPayeeAcc, "settings", "settings-categories-error");
    }

    const profForm = document.getElementById("profile-form");
    if (profForm) {
      profForm.addEventListener("input", (e) => {
        if (
          e.target &&
          (e.target.id === "trend-override-category-select" ||
            e.target.id === "prof-intraday-poll-interval")
        ) {
          return;
        }
        HAS_UNCOMMITTED_INPUT = true;
        if (e.target) {
          syncFieldAriaInvalid(e.target, false);
        }
        clearProfileErrorBanner();
        if (e.target && e.target.id === "prof-planned-retirement-spend") {
          const retSpendModeSel = document.getElementById("prof-retirement-spend-mode");
          if (retSpendModeSel) retSpendModeSel.value = "planned_budget";
        }
        if (e.target && e.target.closest("#starting-estimates-accordion")) {
          MANUAL_STARTING_ESTIMATES_OPEN = true;
        }
        syncTrendControlsVisualHints();
        syncProfileFormDynamicState();
        setProfileSaveBadge("editing", "Editing…");
      });

      profForm.addEventListener(
        "change",
        runUiAsync(async (e) => {
          if (e.target && e.target.id === "trend-override-category-select") {
            const nextCat = String(e.target.value || "stock-etfs");
            const trendRes = validateAndSyncActiveTrendCategoryIntoDraft((el, msg) =>
              failProfileField(el, msg, { focusInvalid: true })
            );
            if (!trendRes || !trendRes.valid) {
              e.target.value = ACTIVE_TREND_CATEGORY;
              HAS_UNCOMMITTED_INPUT = true;
              return;
            }
            populateTrendCategoryInputs(nextCat);
            return;
          }
          if (e.target && e.target.id === "prof-intraday-poll-interval") {
            const rawIntra = String(e.target.value || "1h").trim();
            const nextIntra = ["15m", "1h", "Manual"].includes(rawIntra) ? rawIntra : "1h";
            setProfileSaveBadge("saving", "Saving…");
            await patchProfileField({ intraday_poll_interval: nextIntra });
            if (LAST_SAVED_PAYLOAD_JSON) {
              try {
                const savedObj = JSON.parse(LAST_SAVED_PAYLOAD_JSON);
                savedObj.intraday_poll_interval = nextIntra;
                LAST_SAVED_PAYLOAD_JSON = JSON.stringify(savedObj);
              } catch (_) {}
            }
            HAS_UNCOMMITTED_INPUT = false;
            setProfileSaveBadge("saved", "Saved");
            return;
          }
          if (e.target && e.target.id === "prof-defensive-sweep-select") {
            syncProfileFormDynamicState();
            if (e.target.value === "__custom__") {
              const customEl = document.getElementById("prof-defensive-sweep-custom");
              if (customEl && typeof customEl.focus === "function") {
                customEl.focus();
              }
              if (!String(customEl?.value ?? "").trim()) {
                HAS_UNCOMMITTED_INPUT = true;
                setProfileSaveBadge("editing", "Editing…");
                return;
              }
            }
          }
          if (e.target && e.target.closest("#starting-estimates-accordion")) {
            MANUAL_STARTING_ESTIMATES_OPEN = true;
          }
          HAS_UNCOMMITTED_INPUT = true;
          if (e.target && e.target.id === "prof-has-partner") {
            const fsSel = document.getElementById("prof-filing-status");
            const hsInp = document.getElementById("prof-household-size");
            if (e.target.checked) {
              if (fsSel && fsSel.value !== "married_filing_jointly") {
                fsSel.value = "married_filing_jointly";
              }
              if (hsInp && Number(hsInp.value || 1) < 2) hsInp.value = "2";
            } else if (fsSel && fsSel.value === "married_filing_jointly") {
              fsSel.value = "single";
              if (hsInp && Number(hsInp.value || 2) === 2) hsInp.value = "1";
            }
          } else if (e.target && e.target.id === "prof-filing-status") {
            const hasPartnerChk = document.getElementById("prof-has-partner");
            const hsInp = document.getElementById("prof-household-size");
            if (hasPartnerChk) {
              if (e.target.value === "married_filing_jointly") {
                hasPartnerChk.checked = true;
                if (hsInp && Number(hsInp.value || 1) < 2) hsInp.value = "2";
              } else {
                hasPartnerChk.checked = false;
                if (e.target.value === "single" && hsInp && Number(hsInp.value || 2) === 2) {
                  hsInp.value = "1";
                }
              }
            }
          } else if (e.target && e.target.id === "prof-state") {
            const nextState = String(e.target.value || "").trim().toUpperCase();
            const stateMap = getStateRatesMap();
            const entry = stateMap[nextState];
            const stateTaxInp = document.getElementById("prof-state-tax");
            if (entry && Array.isArray(entry) && stateTaxInp) {
              stateTaxInp.value = String(entry[1]);
              syncFieldAriaInvalid(stateTaxInp, false);
            }
            syncStateTaxExemptHint();
          }
          syncTrendControlsVisualHints();
          syncProfileFormDynamicState();
          await enqueueProfileSave({ focusInvalid: false });
        })
      );

      profForm.addEventListener(
        "focusout",
        runUiAsync(async () => {
          if (HAS_UNCOMMITTED_INPUT) {
            await enqueueProfileSave({ focusInvalid: false });
          }
        })
      );

      profForm.addEventListener(
        "submit",
        runUiAsync(async (e) => {
          e.preventDefault();
          await enqueueProfileSave({ focusInvalid: true });
        })
      );
    }

    const startEstAcc = document.getElementById("starting-estimates-accordion");
    if (startEstAcc) {
      const startEstSum = Array.from(startEstAcc.children || []).find(
        (c) => String(c.tagName || "").toUpperCase() === "SUMMARY"
      );
      startEstSum?.addEventListener("click", () => {
        PENDING_PROGRAMMATIC_ACCORDION_OPEN = null;
      });
      startEstAcc.addEventListener("toggle", () => {
        if (
          PENDING_PROGRAMMATIC_ACCORDION_OPEN !== null &&
          Boolean(startEstAcc.open) === PENDING_PROGRAMMATIC_ACCORDION_OPEN
        ) {
          PENDING_PROGRAMMATIC_ACCORDION_OPEN = null;
          return;
        }
        PENDING_PROGRAMMATIC_ACCORDION_OPEN = null;
        MANUAL_STARTING_ESTIMATES_OPEN = Boolean(startEstAcc.open);
      });
    }

    applyStaticDemoSettingsLock();
  }

  async function revealStartingEstimatesFieldset() {
    MANUAL_STARTING_ESTIMATES_OPEN = true;
    await WC.ui.focusInlineProfileSettings();
    syncProfileFormDynamicState();
    const accEl =
      document.getElementById("starting-estimates-accordion") ||
      document.getElementById("starting-estimates-fieldset");
    if (accEl && typeof accEl.scrollIntoView === "function") {
      accEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    const threshSel = document.getElementById("prof-bootstrap-threshold");
    if (threshSel && typeof threshSel.focus === "function") {
      threshSel.focus();
    }
  }

  function renderGrid(gridEl, _state) {
    if (gridEl) {
      gridEl.innerHTML = "";
      gridEl.hidden = true;
    }
    populateInlineProfileForm(false);
    syncExternalSourcesDynamicState();
    renderSettingsDatafileStrip();
    renderSettingsCategoriesCard();
    WC.ui.refreshSettingsNetworkAccess?.();
    applyStaticDemoSettingsLock();
  }

  function onProfileSynced(profile) {
    if (!profile || typeof profile !== "object") return;
    const rawVer = profile.version ?? profile.user_profile_version;
    if (rawVer !== undefined && rawVer !== null && Number.isFinite(Number(rawVer))) {
      LOADED_PROFILE_VERSION = Number(rawVer);
    }
    if (!HAS_UNCOMMITTED_INPUT) {
      if (profile.enable_simplefin !== undefined) {
        const sfEl = document.getElementById("prof-enable-simplefin");
        if (sfEl) sfEl.checked = Boolean(profile.enable_simplefin);
        syncExternalSourcesDynamicState();
      }
      if (WC.state.activeTab !== "settings") {
        populateInlineProfileForm(false);
      }
    }
    applyStaticDemoSettingsLock();
  }

  function onStateUpdated({ resetDirtyForms, payload }) {
    if (resetDirtyForms) {
      HAS_UNCOMMITTED_INPUT = false;
      PENDING_SETTINGS_RECALC = false;
    }
    if (IN_FLIGHT_PATCH_COUNT === 0 && payload?.user_profile?.version) {
      LOADED_PROFILE_VERSION = Number(payload.user_profile.version);
    }
    populateInlineProfileForm(resetDirtyForms);
    syncExternalSourcesDynamicState();
    if (!resetDirtyForms && HAS_UNCOMMITTED_INPUT && payload) {
      syncSettingsLiveDerivedPanels(payload);
    }
    renderSettingsDatafileStrip();
    renderSettingsCategoriesCard();
    applyStaticDemoSettingsLock();
  }

  function onDashboardPrewarmed({ payload }) {
    if (!HAS_UNCOMMITTED_INPUT && IN_FLIGHT_PATCH_COUNT === 0) {
      PENDING_SETTINGS_RECALC = false;
      setProfileSaveBadge(
        "muted",
        WC.isStaticDemo?.() ? "Read-only in demo" : "Saved automatically"
      );
      if (payload?.user_profile?.version) {
        LOADED_PROFILE_VERSION = Number(payload.user_profile.version);
      }
    }
  }

  WC.ui.applyStaticDemoSettingsLock = applyStaticDemoSettingsLock;
  WC.ui.syncExternalSourcesDynamicState = syncExternalSourcesDynamicState;

  WC.registerTab("settings", {
    init,
    renderGrid,
    onStateUpdated,
    onDashboardPrewarmed,
    onProfileSynced,
    applyStaticDemoSettingsLock,
    revealStartingEstimatesFieldset,
    hasInvalidSettingsInputs,
    flushPendingSaveOnly,
    flushPendingAndRecalculate,
    resetLoadedDatafileFlags: () => {
      PENDING_SETTINGS_RECALC = false;
      HAS_UNCOMMITTED_INPUT = false;
    },
    hasUncommittedOrInFlight: () => Boolean(HAS_UNCOMMITTED_INPUT || IN_FLIGHT_PATCH_COUNT > 0),
    shouldDeferBackgroundRefresh,
    needsExitFlush,
  });
})();
