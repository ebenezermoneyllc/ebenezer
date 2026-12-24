/**
 * Ebenezer Money Shared Chart Axes, Quick Start & Diagnostics (`eb_charts_shared.js`)
 *
 * Provides `resolveLogFloorDollars`, `buildCleanLogCurrencyAxis`, the Tax Assumptions
 * reference panel, the 3-minute quick-start disclosure, and Zero-PII diagnostic
 * accordion helpers.
 *
 * Zero financial math runs in JavaScript; zero raw hex or hardcoded rgba literals.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before eb_charts_shared.js");
  }

  const { escapeHtml } = WC.fmt;
  const { showNotice, runUiAsync } = WC.ui;

  function resolveDiagnosticHostDialog(rootEl) {
    if (!rootEl) return null;
    if (rootEl.tagName === "DIALOG") return rootEl;
    if (typeof rootEl.closest === "function") {
      const parentDlg = rootEl.closest("dialog");
      if (parentDlg) return parentDlg;
    }
    return rootEl;
  }

  function clearImportDiagnosticAccordion(rootEl) {
    const scope = resolveDiagnosticHostDialog(rootEl);
    if (!scope || typeof scope.querySelector !== "function") return;
    const acc = scope.querySelector(".import-diagnostic-accordion");
    if (!acc) return;
    acc.open = false;
    acc.hidden = true;
    const ta = acc.querySelector(".import-diagnostic-textarea");
    if (ta) ta.value = "";
    const statusEl = acc.querySelector('[role="status"]');
    if (statusEl) statusEl.textContent = "";
    const mailLink = acc.querySelector('a[href^="mailto:"]');
    if (mailLink) mailLink.setAttribute("href", "mailto:support@ebenezermoney.com");
  }

  function populateImportDiagnosticAccordion(
    rootEl,
    reportText,
    supportEmail = "support@ebenezermoney.com"
  ) {
    const scope = resolveDiagnosticHostDialog(rootEl);
    if (!scope || typeof scope.querySelector !== "function") return;
    const cleanReport = String(reportText || "").trim();
    if (!cleanReport) {
      clearImportDiagnosticAccordion(scope);
      return;
    }
    const acc = scope.querySelector(".import-diagnostic-accordion");
    if (!acc) return;
    const ta = acc.querySelector(".import-diagnostic-textarea");
    if (ta) ta.value = cleanReport;
    const statusEl = acc.querySelector('[role="status"]');
    if (statusEl) statusEl.textContent = "";
    const emailClean = String(supportEmail || "support@ebenezermoney.com").trim() || "support@ebenezermoney.com";
    const mailLink = acc.querySelector('a[href^="mailto:"]');
    if (mailLink) {
      const mailHref =
        "mailto:" +
        emailClean +
        "?subject=" +
        encodeURIComponent("Ebenezer Money Import Format Diagnostic") +
        "&body=" +
        encodeURIComponent(cleanReport);
      mailLink.setAttribute("href", mailHref);
      mailLink.textContent = `Email ${emailClean}`;
    }
    acc.open = false;
    acc.hidden = false;
  }

  // -------------------------------------------------------------------------
  // Shared Chart Axes, Quick Start & Tax Reference Renderers
  // -------------------------------------------------------------------------
  function resolveLogFloorDollars(startWealth, baseFloorDollars) {
    const cfg = WC.viz();
    const base = Math.max(
      100,
      Number(
        baseFloorDollars ??
          cfg.wealth_cone?.survival_floor_dollars ??
          WC.state.runtimeConfig?.defaults?.survival_floor_dollars ??
          1000
      )
    );
    const sw = Number(startWealth || 0);
    if (!Number.isFinite(sw) || sw <= base * 10) {
      return base;
    }
    const tenth = sw / 10;
    const pow10 = Math.pow(10, Math.floor(Math.log10(tenth) + 1e-12));
    return Math.max(base, pow10);
  }

  function cleanCompactUnit(scaled) {
    const rounded = Math.round(scaled * 100) / 100;
    if (Math.abs(rounded - Math.round(rounded)) < 1e-6) {
      return String(Math.round(rounded));
    }
    if (Math.abs(rounded * 10 - Math.round(rounded * 10)) < 1e-6) {
      return rounded.toFixed(1);
    }
    return rounded.toFixed(2);
  }

  function fmtCompactCurrency(val) {
    const num = Number(val || 0);
    if (num >= 1e9) return "$" + cleanCompactUnit(num / 1e9) + "B";
    if (num >= 1e6) return "$" + cleanCompactUnit(num / 1e6) + "M";
    if (num >= 1e3) return "$" + cleanCompactUnit(num / 1e3) + "k";
    return "$" + Math.round(num).toLocaleString("en-US");
  }

  const BRAND_STAMP_NAME = "eb_brand_stamp";
  const BRAND_STAMP_TEXT = "ebenezermoney.com";

  function withBrandStamp(layout, opts = {}) {
    if (!layout || typeof layout !== "object") return layout;
    const cfg = WC.viz();
    const sem = cfg.semantic || {};
    const chartCfg = cfg.charts || {};
    const stampColor = sem.text_muted ? WC.rgba(sem.text_muted, 0.52) : "";
    const isSankey = Boolean(opts && opts.sankey);
    const isAxisless = isSankey || Boolean(opts && opts.axisless);
    const xTitle = layout.xaxis && layout.xaxis.title;
    const hasXTitle = Boolean(
      xTitle && (typeof xTitle === "string" ? xTitle.trim() : String(xTitle.text || "").trim())
    );
    const needsDeepMargin = !isAxisless && (hasXTitle || Boolean(opts && opts.categoryAxis));
    const minBottom = isSankey ? 22 : isAxisless ? 28 : needsDeepMargin ? 52 : 42;
    const yShift = isSankey ? -4 : isAxisless ? -8 : needsDeepMargin ? -36 : -24;
    const prevMargin = layout.margin && typeof layout.margin === "object" ? layout.margin : {};
    layout.margin = {
      ...prevMargin,
      b: Math.max(Number(prevMargin.b ?? minBottom), minBottom),
    };
    const prevAnnots = Array.isArray(layout.annotations)
      ? layout.annotations.filter((a) => !a || a.name !== BRAND_STAMP_NAME)
      : [];
    layout.annotations = [
      ...prevAnnots,
      {
        name: BRAND_STAMP_NAME,
        text: BRAND_STAMP_TEXT,
        xref: "paper",
        yref: "paper",
        x: 1,
        y: 0,
        xanchor: "right",
        yanchor: "top",
        yshift: yShift,
        showarrow: false,
        captureevents: false,
        font: {
          family: chartCfg.font_family,
          size: 10,
          color: stampColor,
        },
      },
    ];
    return layout;
  }

  function buildCleanLogCurrencyAxis(minVal, maxVal, opts = {}) {
    const hasDepleted = Boolean(opts && opts.hasDepleted);
    const hasClampedFloor = hasDepleted || Boolean(opts && opts.hasClampedFloor);
    const cfg = WC.viz();
    const gridColor = cfg.wealth_cone?.grid_color || "";
    const floorDollars = Math.max(
      100,
      Number(
        opts?.floorDollars ??
          cfg.wealth_cone?.survival_floor_dollars ??
          WC.state.runtimeConfig?.defaults?.survival_floor_dollars ??
          1000
      )
    );
    const safeMin = Math.max(floorDollars, Number(minVal || floorDollars));
    const safeMax = Math.max(safeMin, Number(maxVal || safeMin));
    const loBound = hasClampedFloor
      ? floorDollars * 0.9
      : Math.max(floorDollars * 0.9, safeMin * 0.88);
    const hiBound = Math.max(loBound * 1.25, safeMax * 1.12);
    const decadeSpan = Math.log10(hiBound) - Math.log10(loBound);

    let multipliers;
    if (decadeSpan <= 0.45) {
      multipliers = [1, 1.2, 1.5, 1.8, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9];
    } else if (decadeSpan <= 1.25) {
      multipliers = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5, 8];
    } else if (decadeSpan <= 2.6) {
      multipliers = [1, 2, 5];
    } else if (decadeSpan <= 4.5) {
      multipliers = [1, 5];
    } else {
      multipliers = [1];
    }

    const minExp = Math.max(2, Math.floor(Math.log10(loBound)));
    const maxExp = Math.min(10, Math.ceil(Math.log10(hiBound)));
    const candidates = [];
    for (let exp = minExp; exp <= maxExp; exp += 1) {
      const base = Math.pow(10, exp);
      for (const m of multipliers) {
        const val = Math.round(m * base);
        if (val >= loBound && val <= hiBound) {
          candidates.push(val);
        }
      }
    }
    let chosen = Array.from(new Set(candidates)).sort((a, b) => a - b);
    if (hasClampedFloor && !chosen.includes(floorDollars)) {
      chosen.unshift(floorDollars);
    }
    if (chosen.length > 8) {
      const stride = Math.ceil(chosen.length / 6);
      const thinned = chosen.filter((_v, idx) => idx % stride === 0);
      if (hasClampedFloor && !thinned.includes(floorDollars)) {
        thinned.unshift(floorDollars);
      }
      chosen = thinned;
    }
    if (chosen.length < 2) {
      const mid = Math.sqrt(loBound * hiBound);
      const roundNice = (x) => {
        if (x >= 1e6) return Math.round(x / 100000) * 100000;
        if (x >= 1e4) return Math.round(x / 1000) * 1000;
        return Math.max(floorDollars, Math.round(x / 100) * 100);
      };
      chosen = Array.from(
        new Set([
          hasClampedFloor ? floorDollars : roundNice(safeMin),
          roundNice(mid),
          roundNice(safeMax),
        ])
      ).sort((a, b) => a - b);
    }

    const fmtStop = (v) => {
      if (hasClampedFloor && v === floorDollars) {
        const floorLbl = fmtCompactCurrency(floorDollars);
        return hasDepleted ? `≤${floorLbl} (Depleted)` : `≤${floorLbl}`;
      }
      return fmtCompactCurrency(v);
    };
    return {
      type: "log",
      range: [Math.log10(loBound), Math.log10(hiBound)],
      tickmode: "array",
      tickvals: chosen,
      ticktext: chosen.map(fmtStop),
      gridcolor: gridColor,
      zeroline: false,
    };
  }

  function renderThreeMinuteQuickStartHtml() {
    const accts = WC.state.payload?.widgets?.account_registers?.accounts || [];
    const txs = WC.state.payload?.widgets?.account_registers?.transactions || [];
    if (accts.length > 0 || txs.length > 0) {
      return "";
    }
    return `
      <details class="quick-start-details" open>
        <summary>Start from today's statement balances in 3 minutes (no 15-year history needed)</summary>
        <ol class="quick-start-steps">
          <li><strong>Add your accounts</strong> — checking, savings, brokerage, IRA/401(k), Roth, HSA, cards, or loans.</li>
          <li><strong>Set opening balances</strong> — Enter today's starting cash, share counts, and cost basis (no past history needed).</li>
          <li><strong>Review profile details &amp; import going forward</strong> — confirm ages and yearly spending on Settings, migrate from Quicken or Moneydance, or explore a sample household file first.</li>
        </ol>
        <div class="button-row">
          <button type="button" class="btn btn-primary btn-sm" data-open-dialog="account-add-dialog">1. Add account</button>
          <button type="button" class="btn btn-sm" data-open-dialog="opening-setup-dialog">2. Set opening balances</button>
          <button type="button" class="btn btn-sm" data-goto-profile-settings="true">3. Profile &amp; spending</button>
          <button type="button" class="btn btn-sm" data-open-dialog="program-migration-dialog">Import from Quicken / Moneydance</button>
          <button type="button" class="btn btn-sm" data-open-csv-mapper="paste">Paste spreadsheet / CSV</button>
          <button type="button" class="btn btn-sm" data-load-demo="true">Explore sample households…</button>
          <button type="button" class="btn btn-sm" data-reopen-welcome-wizard="true">Re-open Setup Guide</button>
        </div>
      </details>
    `;
  }

  function renderTaxAssumptionsBody(taxRef, planAssumptions) {
    if (!taxRef || !taxRef.standard_deduction || !taxRef.healthcare || !taxRef.retirement) {
      return "<p>Tax assumptions loading…</p>";
    }
    const yr = Number(taxRef.tax_year);
    const std = taxRef.standard_deduction;
    const addOn = taxRef.age_65_add_on;
    const capLoss = taxRef.capital_loss_limit;
    const sb = taxRef.senior_bonus;
    const sbLimits = sb.limits;
    const seniorPhasePct = Math.round(Number(sb.phaseout_rate_per_senior) * 100);
    const hc = taxRef.healthcare;
    const medBaseVal = Number(hc.medicare_base_premium_annual);
    const medBaseStr = medBaseVal.toLocaleString(undefined, {
      minimumFractionDigits: Number.isInteger(medBaseVal) ? 0 : 2,
      maximumFractionDigits: 2,
    });
    const pg48 = hc.poverty_guidelines.contiguous_48;
    const fplSingle = Number(pg48["1"]);
    const fplCouple = fplSingle + Number(pg48.additional_person);
    const irmaaMfjT1 = Math.round(Number(hc.irmaa_tiers.married_filing_jointly[0]) / 1000);
    const irmaaSingleT1 = Math.round(Number(hc.irmaa_tiers.single[0]) / 1000);
    const irmaaCosts = hc.irmaa_costs_per_person;
    const irmaaMinCost = Math.round(Number(irmaaCosts[0]));
    const irmaaMaxCost = Math.round(Number(irmaaCosts[irmaaCosts.length - 1]));
    const acaTable = hc.aca_applicable_percentages;
    const acaMinPct = (Number(acaTable[0][1]) * 100).toFixed(2).replace(/\.?0+$/, "");
    const acaMaxPct = (Number(acaTable[acaTable.length - 1][1]) * 100)
      .toFixed(2)
      .replace(/\.?0+$/, "");
    const ret = taxRef.retirement;
    const cLim = ret.contribution_limits;
    const rmdAges = ret.rmd_start_ages;
    const pa = planAssumptions || WC.state.payload?.plan_assumptions || {};
    const fi = pa.fixed_income_sleeves || null;
    const fiRatesHtml = fi
      ? `
            <li><strong>Taxable Bond &amp; Cash Interest (Form 1040 Line 2b):</strong> Estimated automatically from your portfolio's bond and cash weights using full-sample Treasury yields: <strong>${escapeHtml(
              fi.bond_yield_ticker || "^TNX"
            )}</strong> 10-Yr Treasury <strong>${Number(fi.bond_nominal_yield_pct).toFixed(
              2
            )}%</strong>${
              fi.bond_yield_window ? ` [${escapeHtml(fi.bond_yield_window)}]` : ""
            } and <strong>${escapeHtml(
              fi.cash_yield_ticker || "^IRX"
            )}</strong> 13-Wk T-Bill <strong>${Number(fi.cash_nominal_yield_pct).toFixed(
              2
            )}%</strong>${
              fi.cash_yield_window ? ` [${escapeHtml(fi.cash_yield_window)}]` : ""
            }.</li>
            <li><strong>Fixed-Income Sleeves:</strong> Derived automatically from market history net of inflation — <strong>${escapeHtml(
              fi.bond_ticker || "BND"
            )}</strong> ${Number(fi.bond_real_return_pct).toFixed(1)}% real (${Number(
              fi.bond_volatility_pct
            ).toFixed(1)}% σ) and <strong>${escapeHtml(
              fi.cash_ticker || "BIL"
            )}</strong> ${Number(fi.cash_real_return_pct).toFixed(1)}% real (${Number(
              fi.cash_volatility_pct
            ).toFixed(1)}% σ).</li>
      `
      : `
            <li><strong>Taxable Bond &amp; Cash Interest (Form 1040 Line 2b):</strong> Estimated automatically from bond and cash weights using full-sample ^TNX (10-Yr Treasury) and ^IRX (13-Wk T-Bill) yields.</li>
            <li><strong>Fixed-Income Sleeves:</strong> Derived automatically from BND and BIL historical price series net of inflation.</li>
      `;

    return `
      <div class="tax-assumptions-grid">
        <div class="tax-assump-card">
          <h4>Standard Deductions &amp; Age 65+ Bonus (${yr})</h4>
          <ul>
            <li><strong>MFJ:</strong> $${Number(std.married_filing_jointly).toLocaleString()} (+$${Number(addOn.married_filing_jointly).toLocaleString()}/senior)</li>
            <li><strong>Single:</strong> $${Number(std.single).toLocaleString()} (+$${Number(addOn.single).toLocaleString()}/senior)</li>
            <li><strong>Head of Household:</strong> $${Number(std.head_of_household).toLocaleString()} (+$${Number(addOn.head_of_household ?? addOn.single).toLocaleString()}/senior)</li>
            <li><strong>Married Filing Separately:</strong> $${Number(std.married_filing_separately).toLocaleString()} (+$${Number(addOn.married_filing_separately ?? addOn.married_filing_jointly).toLocaleString()}/senior · $0 Senior Bonus · $0 ACA credit · 85% SS taxable from $0)</li>
            <li><strong>Capital Loss Deduction Limit:</strong> $${Number(capLoss.married_filing_jointly).toLocaleString()}/yr ($${Number(capLoss.married_filing_separately).toLocaleString()} MFS)</li>
          </ul>
        </div>

        <div class="tax-assump-card">
          <h4>OBBBA Senior Bonus (§70103) &amp; Sunset</h4>
          <p style="margin:0 0 0.35rem;line-height:1.45;">
            $${Number(sb.amount_per_senior).toLocaleString()} extra deduction per senior 65+ ($0 MFS). Phases out at ${seniorPhasePct}% per qualifying senior (${seniorPhasePct * 2}% combined for 2 seniors MFJ) above $${Number(sbLimits.married_filing_jointly).toLocaleString()} MFJ / $${Number(sbLimits.single).toLocaleString()} Single or HOH.
          </p>
          <div class="tax-assump-sunset">
            ⚠️ <strong>Scheduled Sunset:</strong> ${escapeHtml(sb.sunset_status)}
          </div>
        </div>

        <div class="tax-assump-card">
          <h4>Medicare &amp; Healthcare Costs (${yr})</h4>
          <ul>
            <li><strong>Medicare Part B Base:</strong> $${medBaseStr}/yr per person</li>
            <li><strong>IRMAA 2-Year Lookback:</strong> Tier 1 starts at $${irmaaMfjT1}k MFJ / $${irmaaSingleT1}k Single &amp; HOH (adds +$${irmaaMinCost.toLocaleString()}/yr per person up to +$${irmaaMaxCost.toLocaleString()}/yr at Tier ${irmaaCosts.length}; MFS jumps to Tier 4/5 surcharges above $${Math.round(Number((hc.irmaa_tiers.married_filing_separately || [109000])[0]) / 1000)}k)</li>
            <li><strong>${yr} Federal Poverty Level:</strong> $${fplSingle.toLocaleString()} (Single) / $${fplCouple.toLocaleString()} (Couple)</li>
            <li><strong>ACA Benchmark Silver:</strong> Capped between ${acaMinPct}% and ${acaMaxPct}% of household income up to 400% FPL ($0 credit on MFS)</li>
          </ul>
        </div>

        <div class="tax-assump-card">
          <h4>Retirement Limits &amp; Inflation Deflation</h4>
          <ul>
            <li><strong>401(k) / 403(b) Max:</strong> $${Number(cLim["401k_single"]).toLocaleString()} per worker ($${Number(cLim["401k_married_joint"]).toLocaleString()} MFJ if both spouses participate; +$${Number(cLim["401k_catchup_50_plus"]).toLocaleString()} catch-up each at 50+)</li>
            <li><strong>IRA Max:</strong> $${Number(cLim.ira_single).toLocaleString()} per person ($${(Number(cLim.ira_single) * 2).toLocaleString()} MFJ with spousal IRA) · <strong>HSA Family:</strong> $${Number(cLim.hsa_family).toLocaleString()}</li>
            <li><strong>SECURE 2.0 RMD Ages:</strong> Age ${rmdAges.born_1950_or_earlier} (born ≤1950), ${rmdAges.born_1951_to_1959} (1951–1959), ${rmdAges.born_1960_or_later} (≥1960)</li>
            ${
              ret.rmd_table_scope_note
                ? `<li><strong>${escapeHtml(ret.rmd_life_table)}:</strong> ${escapeHtml(ret.rmd_table_scope_note)}</li>`
                : ""
            }
            <li><strong>Unindexed Constants:</strong> ${escapeHtml(ret.unindexed_constants_note)}</li>
          </ul>
        </div>

        <div class="tax-assump-card">
          <h4>Investment Income &amp; Fixed-Income Modeling</h4>
          <ul>
            <li><strong>Equities (Total Return):</strong> Stocks compound on a total-return basis—dividends reinvest as capital growth rather than forced annual taxable distributions.</li>
            ${fiRatesHtml}
          </ul>
        </div>
      </div>
    `;
  }

  function renderTaxAssumptionsPanel(taxRef, planAssumptions) {
    if (!taxRef) return "";
    return `
      <details class="eb-accordion tax-assumptions-panel">
        <summary>
          <span>Tax Assumptions Reference (${Number(taxRef.tax_year)})</span>
        </summary>
        <div class="eb-accordion-body tax-assumptions-content">
          ${renderTaxAssumptionsBody(taxRef, planAssumptions)}
        </div>
      </details>
    `;
  }

  function initSharedChartsAndDiagnosticsListeners() {
    document.addEventListener(
      "click",
      runUiAsync(async (e) => {
        const copyDiagBtn = e.target.closest(
          "#btn-copy-import-diagnostic, #btn-copy-csv-mapper-diagnostic, #btn-copy-program-migration-diagnostic"
        );
        if (copyDiagBtn) {
          const acc = copyDiagBtn.closest(".import-diagnostic-accordion");
          const ta = acc ? acc.querySelector(".import-diagnostic-textarea") : null;
          const statusEl = acc ? acc.querySelector('[role="status"]') : null;
          if (ta && ta.value) {
            if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
              await navigator.clipboard.writeText(ta.value);
              if (statusEl) statusEl.textContent = "Copied!";
              showNotice("Copied anonymous diagnostic report to clipboard.", false);
            } else {
              if (typeof ta.select === "function") ta.select();
              if (statusEl) statusEl.textContent = "Selected text";
              showNotice("Selected anonymous diagnostic report text.", false);
            }
          }
        }
      })
    );
  }

  Object.assign(WC.charts, {
    buildCleanLogCurrencyAxis,
    resolveLogFloorDollars,
    fmtCompactCurrency,
    withBrandStamp,
  });

  Object.assign(WC.ui, {
    renderThreeMinuteQuickStartHtml,
    renderTaxAssumptionsBody,
    renderTaxAssumptionsPanel,
    clearImportDiagnosticAccordion,
    populateImportDiagnosticAccordion,
  });

  WC.registerCoreInit(initSharedChartsAndDiagnosticsListeners);
})();
