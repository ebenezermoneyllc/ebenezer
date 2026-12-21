/**
 * Ebenezer Money Overview Tab (`tab_overview.js`)
 *
 * Renders:
 *   - Card 1: Net Worth & Asset Mix (Tax-Bucket Donut + proportional crimson Debt Pill/Popover + Liquid Asset Mix Donut)
 *   - Card 2: Annual Budget Run-Rate (Phase-aware Savings/Withdrawal Rate Donut + normalization popover + Big Purchases link)
 *   - Card 3: Cash Flow Sankey (12M | Prior Yr | YTD pills, From/To dates, in-memory Top N 3-50, inline color-swatch legend)
 *
 * Zero raw hex or hardcoded rgba literals; all colors read from window.EBENEZER_VIZ_CONFIG via WC.viz() / WC.rgba().
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before tab_overview.js");
  }

  const {
    currency: fmtCurrency,
    signedCurrency: fmtSignedCurrency,
    pct: fmtPct,
    escapeHtml,
    escapePlotlyText,
    todayIsoLocal,
  } = WC.fmt;
  const {
    renderThreeMinuteQuickStartHtml,
    renderWidgetCard,
    drillToRegisterFilter,
    showNotice,
    withGlobalBusy,
    initPopovers,
  } = WC.ui;

  let NW_HISTORY_MODE = "totals";
  let NW_HISTORY_RANGE = "max";
  let NW_HISTORY_SCALE = "log";

  let SANKEY_ACTIVE_PRESET = "12m";
  let SANKEY_START_DATE = "";
  let SANKEY_END_DATE = "";
  let SANKEY_TOPN = 10;
  let SANKEY_CATEGORY_LEVEL = "top";
  let OVERVIEW_SANKEY_DATA = null;
  let SANKEY_FETCH_SEQ = 0;

  let CASHFLOW_ACTIVE_VIEW = "sankey";
  let CASHFLOW_BARS_GRANULARITY = "monthly";
  let CASHFLOW_BARS_MODE = "spending";

  const COMMUNITY_CALLOUT_STORAGE_KEY = "ebenezer_community_callout_v1";
  const COMMUNITY_CALLOUT_MIN_DAYS = 3;
  const DEMO_SCENARIO_SLUGS = new Set([
    "demo_household", "demo_data", "starter_debt_paydown", "pre_retirement_catchup",
    "early_retiree_aca_bridge", "medicare_conversion_window", "rmd_and_inherited_ira",
  ]);

  function isRealLocalHouseholdDatafile(state) {
    if (typeof WC.isStaticDemo === "function" && WC.isStaticDemo()) return false;
    if (String(WC.state?.runtimeConfig?.mode || "local").trim().toLowerCase() !== "local") return false;
    const df = state?.datafiles;
    if (!df || typeof df !== "object") return true;
    const slug = String(df.active_slug || "").trim().toLowerCase();
    if (slug && (slug.startsWith("demo_") || DEMO_SCENARIO_SLUGS.has(slug))) return false;
    if (String(df.active_display_name || "").trim().startsWith("Demo:")) return false;
    const match = Array.isArray(df.files) && slug
      ? df.files.find((it) => String(it?.slug || "").trim().toLowerCase() === slug)
      : null;
    return !(match && (match.is_demo || String(match.display_name || "").trim().startsWith("Demo:")));
  }

  function readCommunityCalloutStorage() {
    try {
      const parsed = JSON.parse(window.localStorage?.getItem(COMMUNITY_CALLOUT_STORAGE_KEY) || "null");
      if (!parsed || typeof parsed !== "object") return { days: [], dismissed: false };
      const days = Array.isArray(parsed.days)
        ? Array.from(new Set(parsed.days.map((d) => String(d || "").trim()).filter((d) => /^\d{4}-\d{2}-\d{2}$/.test(d)))).sort().slice(-10)
        : [];
      return { days, dismissed: Boolean(parsed.dismissed) };
    } catch (_) {
      return { days: [], dismissed: false };
    }
  }

  function writeCommunityCalloutStorage(rec) {
    try {
      window.localStorage?.setItem(
        COMMUNITY_CALLOUT_STORAGE_KEY,
        JSON.stringify({ days: Array.isArray(rec?.days) ? rec.days.slice(-10) : [], dismissed: Boolean(rec?.dismissed) })
      );
    } catch (_) { /* ignore storage quota or disabled localStorage */ }
  }

  function syncCommunityCallout(state) {
    const calloutEl = document.getElementById("overview-community-callout");
    if (!calloutEl) return;
    if (WC.getActiveTab?.() !== "overview" || !isRealLocalHouseholdDatafile(state)) {
      calloutEl.hidden = true;
      return;
    }
    const stored = readCommunityCalloutStorage();
    if (stored.dismissed) {
      calloutEl.hidden = true;
      return;
    }
    const today = String(todayIsoLocal() || "").slice(0, 10);
    if (/^\d{4}-\d{2}-\d{2}$/.test(today) && !stored.days.includes(today)) {
      stored.days = [...stored.days, today].sort().slice(-10);
      writeCommunityCalloutStorage(stored);
    }
    calloutEl.hidden = stored.days.length < COMMUNITY_CALLOUT_MIN_DAYS;
  }

  function dismissCommunityCallout() {
    const stored = readCommunityCalloutStorage();
    stored.dismissed = true;
    writeCommunityCalloutStorage(stored);
    const calloutEl = document.getElementById("overview-community-callout");
    if (calloutEl) calloutEl.hidden = true;
  }

  function buildDonutSvg(slices, emptyTrackColor, donutHoleRatio) {
    const hole = Math.min(0.75, Math.max(0.45, Number(donutHoleRatio || 0.62)));
    const outerR = 94;
    const innerR = outerR * hole;
    const strokeR = (outerR + innerR) / 2;
    const strokeW = outerR - innerR;
    const circumference = 2 * Math.PI * strokeR;

    const positive = (slices || []).filter((s) => Number(s.value || 0) > 0.005);
    const total = positive.reduce((acc, s) => acc + Number(s.value || 0), 0);

    if (positive.length === 0 || total <= 0.005) {
      return `
        <svg viewBox="0 0 200 200" width="100%" height="100%" aria-hidden="true">
          <circle
            cx="100"
            cy="100"
            r="${strokeR.toFixed(2)}"
            fill="none"
            stroke="${escapeHtml(emptyTrackColor)}"
            stroke-width="${strokeW.toFixed(2)}"
          />
        </svg>`;
    }

    let cumOffset = 0;
    const gapPx = positive.length > 1 ? 1.5 : 0;
    const circles = positive
      .map((s) => {
        const rawLen = (Number(s.value) / total) * circumference;
        const segLen = Math.max(0.8, rawLen - gapPx);
        const dashArray = `${segLen.toFixed(2)} ${circumference.toFixed(2)}`;
        const dashOffset = (-cumOffset).toFixed(2);
        cumOffset += rawLen;
        return `<circle cx="100" cy="100" r="${strokeR.toFixed(2)}" fill="none" stroke="${escapeHtml(s.color)}" stroke-width="${strokeW.toFixed(2)}" stroke-dasharray="${dashArray}" stroke-dashoffset="${dashOffset}" transform="rotate(-90 100 100)"><title>${escapeHtml(s.label)}: ${escapeHtml(s.displayValue || fmtCurrency(s.value))}</title></circle>`;
      })
      .join("");

    return `<svg viewBox="0 0 200 200" width="100%" height="100%" aria-hidden="true"><circle cx="100" cy="100" r="${strokeR.toFixed(2)}" fill="none" stroke="${escapeHtml(emptyTrackColor)}" stroke-width="${strokeW.toFixed(2)}" />${circles}</svg>`;
  }

  function buildSwatchLegendHtml(items) {
    const valid = (items || []).filter((it) => Number(it.value || 0) > 0.005);
    if (valid.length === 0) return "";
    return `
      <div class="sankey-legend" style="justify-content:center;">
        ${valid
          .map(
            (it) => `
          <span class="sankey-legend-item">
            <span class="sankey-legend-swatch" style="background:${escapeHtml(it.color)};"></span>
            <span>${escapeHtml(it.label)} <strong>${escapeHtml(it.displayValue)}</strong></span>
          </span>`
          )
          .join("")}
      </div>`;
  }

  function renderNetWorthBucketsCard(state) {
    const wData = state?.widgets?.net_worth_buckets || {};
    const cfg = WC.viz();
    const tb = cfg.tax_buckets || {};
    const ac = cfg.asset_classes || {};
    const sem = cfg.semantic || {};
    const donutHole = cfg.charts?.donut_hole || 0.62;

    // Separate Roth and HSA slices for visual consistency with Accounts and Portfolios;
    // wData.roth_bal remains pooled for Projections' 3D/4D Bellman solver.
    const tradBal = Math.max(0, Number(wData.trad_bal || 0));
    const hsaBal = Math.max(0, Number(wData.hsa_bal || 0));
    const rothOnlyBal = Math.max(0, Number(wData.roth_only_bal || 0));
    const taxableBal = Math.max(0, Number(wData.taxable_bal || 0));
    const cashBal = Math.max(0, Number(wData.cash_bal || 0));
    const otherAssetBal = Math.max(0, Number(wData.other_asset_bal || 0));
    const liabilityBal = Number(wData.liability_bal || 0);
    const liquidNw = Number(wData.liquid_net_worth || 0);
    const totalNw = Number(wData.total_net_worth || 0);

    const grossAssets = tradBal + rothOnlyBal + hsaBal + taxableBal + cashBal + otherAssetBal;
    const nwSlices = [
      { label: "Traditional", value: tradBal, color: tb.traditional, displayValue: fmtCurrency(tradBal) },
      { label: "Roth", value: rothOnlyBal, color: tb.roth_hsa, displayValue: fmtCurrency(rothOnlyBal) },
      { label: "HSA", value: hsaBal, color: tb.hsa, displayValue: fmtCurrency(hsaBal) },
      { label: "Taxable", value: taxableBal, color: tb.taxable, displayValue: fmtCurrency(taxableBal) },
      { label: "Cash", value: cashBal, color: tb.cash, displayValue: fmtCurrency(cashBal) },
      { label: "Home & Other", value: otherAssetBal, color: tb.home_other, displayValue: fmtCurrency(otherAssetBal) },
    ];

    const upcoming = wData.upcoming_summary || {};
    const upcomingEntryCount = Number(upcoming.upcoming_entry_count || 0);
    const afterLiab = Number(upcoming.after_upcoming_liability_bal ?? liabilityBal);
    const absLiab = Math.abs(Math.min(0, liabilityBal));
    const hasLiabDelta =
      upcomingEntryCount > 0 && Math.abs(afterLiab - liabilityBal) >= 0.005;

    let debtPillHtml = "";
    if (liabilityBal < -0.005 || afterLiab < -0.005) {
      const allAccounts = state?.widgets?.account_registers?.accounts || [];
      const liabSum = wData.liability_summary || {};
      const payoffById = new Map(
        (Array.isArray(liabSum.per_account_payoff) ? liabSum.per_account_payoff : []).map((p) => [
          Number(p.account_id),
          p,
        ])
      );
      const liabAccts = allAccounts
        .map((a) => {
          if (a.is_closed) return null;
          const t = String(a.account_type || "").toLowerCase();
          if (t === "other_asset") return null;
          const debtBal = Number(a.cash_balance || 0);
          const endCash = Number(a.ending_cash_balance ?? debtBal);
          const endTotal = Number(a.ending_total_balance ?? a.total_balance ?? debtBal);
          const upCnt = Number(a.upcoming_transaction_count || 0);
          if (debtBal >= -0.005 && endCash >= -0.005) return null;
          const payoffInfo = payoffById.get(Number(a.id)) || null;
          const aprPct = WC.domain.apyYieldToPct(a.apy_yield);
          return {
            id: a.id,
            name: a.name,
            aprPct,
            payoffInfo,
            debtBal,
            endTotal,
            hasDelta: upCnt > 0 && Math.abs(endTotal - Number(a.total_balance ?? debtBal)) >= 0.005,
          };
        })
        .filter(Boolean);
      const ratioPct =
        grossAssets > 0.01 ? Math.min(999, (absLiab / grossAssets) * 100) : 100;
      const liabRowsHtml =
        liabAccts.length > 0
          ? liabAccts
              .map((a) => {
                const p = a.payoffInfo;
                const aprMeta =
                  Number.isFinite(a.aprPct) && a.aprPct > 0
                    ? ` · <span class="field-hint">${fmtPct(a.aprPct, 2)} APR</span>`
                    : "";
                const settledAtRet =
                  Boolean(p?.settled_at_retirement) ||
                  p?.payoff_source === "retirement_lump_sum";
                const payoffMeta = p
                  ? p.is_unscheduled
                    ? ` · <span class="field-hint">Unlinked transfers</span>`
                    : settledAtRet && p.payment_below_interest
                    ? ` · <span class="field-hint">Paid at retirement (payment ≤ interest)</span>`
                    : p.payment_below_interest
                    ? ` · <span class="field-hint">Payment ≤ interest</span>`
                    : settledAtRet
                    ? ` · <span class="field-hint">Paid at retirement${
                        p.retirement_settlement_calendar_year
                          ? " " + p.retirement_settlement_calendar_year
                          : ""
                      }</span>`
                    : p.payoff_calendar_year
                    ? ` · <span class="field-hint">Paid off ${p.payoff_calendar_year}</span>`
                    : ""
                  : "";
                return `
              <div class="app-freshness-row">
                <span>${escapeHtml(a.name)}${aprMeta}${payoffMeta}</span>
                <span>
                  <strong class="${a.debtBal < -0.005 ? "text-red" : ""}">${fmtCurrency(a.debtBal)}</strong>${
                  a.hasDelta
                    ? ` <span class="field-hint">(after upcoming: ${fmtCurrency(a.endTotal)})</span>`
                    : ""
                }
                </span>
              </div>`;
              })
              .join("")
          : `<div class="app-freshness-row"><span>Total liabilities</span><strong class="text-red">${
              absLiab >= 0.005 ? "-" + fmtCurrency(absLiab) : "$0"
            }</strong></div>`;

      let debtSummaryFooterHtml = "";
      if (liabSum && liabSum.has_liabilities) {
        const unlinkedPayoff = (liabSum.per_account_payoff || []).find((p) => p.is_unscheduled);
        if (liabSum.has_unscheduled_debt && unlinkedPayoff) {
          debtSummaryFooterHtml = `
            <div class="debt-popover-summary">
              <span>Loan transfers not linked yet</span>
              <button type="button" class="btn-link" data-goto-unlinked-loan="${
                unlinkedPayoff.account_id
              }">Link transfers in Accounts →</button>
            </div>`;
        } else if (liabSum.has_payment_below_interest) {
          debtSummaryFooterHtml = `
            <div class="debt-popover-summary">
              <span>Payoff status</span>
              <strong class="text-amber">Payment below monthly interest</strong>
            </div>`;
        } else if (
          liabSum.debt_free_years !== null &&
          liabSum.debt_free_years !== undefined &&
          liabSum.debt_free_calendar_year
        ) {
          const allRetirementLumpSum =
            Array.isArray(liabSum.per_account_payoff) &&
            liabSum.per_account_payoff.length > 0 &&
            liabSum.per_account_payoff.every(
              (p) => p.settled_at_retirement || p.payoff_source === "retirement_lump_sum"
            );
          debtSummaryFooterHtml = `
            <div class="debt-popover-summary">
              <span>${allRetirementLumpSum ? "Paid at retirement" : "Projected Debt-Free"}</span>
              <strong>${Number(liabSum.debt_free_years).toFixed(1)} yrs (${
            liabSum.debt_free_calendar_year
          })</strong>
            </div>`;
        } else {
          debtSummaryFooterHtml = `
            <div class="debt-popover-summary">
              <span>Projected Debt-Free</span>
              <strong>45+ yrs</strong>
            </div>`;
        }
      }

      const todayLiabDisplay = absLiab >= 0.005 ? `-${fmtCurrency(absLiab)}` : "$0";
      const afterLiabDisplay =
        afterLiab < -0.005 ? `-${fmtCurrency(Math.abs(afterLiab))}` : "$0";

      debtPillHtml = `
        <button
          type="button"
          class="debt-pill"
          data-debt-pill="true"
          popovertarget="overview-debt-popover"
          aria-label="View liabilities breakdown (${fmtCurrency(absLiab)})"
        >
          <span>Liabilities</span>
          <span>${todayLiabDisplay}</span>
          ${absLiab >= 0.005 ? `<span class="field-hint">(${fmtPct(ratioPct, 1)} of assets)</span>` : ""}
          ${hasLiabDelta ? `<span>· After upcoming: ${afterLiabDisplay}</span>` : ""}
        </button>
        <div
          id="overview-debt-popover"
          popover="auto"
          class="eb-popover"
          role="dialog"
          aria-label="Liabilities breakdown"
        >
          <strong>Liabilities Breakdown</strong>
          <div class="app-freshness-list">${liabRowsHtml}</div>
          ${debtSummaryFooterHtml}
        </div>`;
    }

    let upcomingStripHtml = "";
    if (upcomingEntryCount > 0) {
      const xferCount = Number(upcoming.upcoming_transfer_count || 0);
      const xferAmt = Number(upcoming.upcoming_transfer_amount || 0);
      const nonXferCount = Number(upcoming.upcoming_non_transfer_count || 0);
      const nonXferNet = Number(upcoming.upcoming_non_transfer_net || 0);

      const eventSummary =
        xferCount > 0 && nonXferCount === 0
          ? `${xferCount} upcoming ${xferCount === 1 ? "transfer" : "transfers"} (${fmtCurrency(xferAmt)})`
          : `${upcomingEntryCount} upcoming ${
              upcomingEntryCount === 1 ? "entry" : "entries"
            }${Math.abs(nonXferNet) >= 0.5 ? ` (${fmtSignedCurrency(nonXferNet)} net)` : ""}`;

      const transitions = [];
      const afterTrad = Math.max(0, Number(upcoming.after_upcoming_trad_bal ?? tradBal));
      const afterHsa = Math.max(0, Number(upcoming.after_upcoming_hsa_bal ?? hsaBal));
      const afterRothOnly = Math.max(
        0,
        Number(upcoming.after_upcoming_roth_only_bal ?? rothOnlyBal)
      );
      const afterTaxable = Math.max(0, Number(upcoming.after_upcoming_taxable_bal ?? taxableBal));
      const afterCash = Math.max(0, Number(upcoming.after_upcoming_cash_bal ?? cashBal));
      const afterOther = Math.max(0, Number(upcoming.after_upcoming_other_asset_bal ?? otherAssetBal));
      const afterTotalNw = Number(upcoming.after_upcoming_total_net_worth ?? totalNw);

      if (Math.abs(afterCash - cashBal) >= 0.5) {
        transitions.push(`Cash ${fmtCurrency(cashBal)} → ${fmtCurrency(afterCash)}`);
      }
      if (Math.abs(afterLiab - liabilityBal) >= 0.5) {
        const liabFrom = liabilityBal < -0.005 ? `-${fmtCurrency(Math.abs(liabilityBal))}` : "$0";
        const liabTo = afterLiab < -0.005 ? `-${fmtCurrency(Math.abs(afterLiab))}` : "$0";
        transitions.push(`Liabilities ${liabFrom} → ${liabTo}`);
      }
      if (Math.abs(afterTrad - tradBal) >= 0.5) {
        transitions.push(`Traditional ${fmtCurrency(tradBal)} → ${fmtCurrency(afterTrad)}`);
      }
      if (Math.abs(afterRothOnly - rothOnlyBal) >= 0.5) {
        transitions.push(`Roth ${fmtCurrency(rothOnlyBal)} → ${fmtCurrency(afterRothOnly)}`);
      }
      if (Math.abs(afterHsa - hsaBal) >= 0.5) {
        transitions.push(`HSA ${fmtCurrency(hsaBal)} → ${fmtCurrency(afterHsa)}`);
      }
      if (Math.abs(afterTaxable - taxableBal) >= 0.5) {
        transitions.push(`Taxable ${fmtCurrency(taxableBal)} → ${fmtCurrency(afterTaxable)}`);
      }
      if (Math.abs(afterOther - otherAssetBal) >= 0.5) {
        transitions.push(`Home & Other ${fmtCurrency(otherAssetBal)} → ${fmtCurrency(afterOther)}`);
      }
      if (Math.abs(afterTotalNw - totalNw) >= 0.5) {
        transitions.push(`Net Worth ${fmtCurrency(totalNw)} → ${fmtCurrency(afterTotalNw)}`);
      }

      const affectedAccounts = Array.isArray(upcoming.affected_accounts)
        ? upcoming.affected_accounts
        : [];
      const affectedRowsHtml =
        affectedAccounts.length > 0
          ? affectedAccounts
              .map(
                (acc) => `
              <div class="app-freshness-row">
                <span>${escapeHtml(acc.name)}${
                  acc.next_upcoming_date
                    ? ` <span class="field-hint">(${escapeHtml(acc.next_upcoming_date)})</span>`
                    : ""
                }</span>
                <span><strong>${fmtCurrency(acc.today_balance)}</strong> → <strong>${fmtCurrency(
                  acc.after_upcoming_balance
                )}</strong></span>
              </div>`
              )
              .join("")
          : `<div class="app-freshness-row"><span>Upcoming entries</span><strong>${upcomingEntryCount}</strong></div>`;

      const transitionsHtml =
        transitions.length > 0
          ? `<span>· ${escapeHtml(transitions.join(" · "))}</span>`
          : "";

      upcomingStripHtml = `
        <div id="overview-upcoming-strip" class="overview-upcoming-strip">
          <div class="overview-upcoming-strip-main">
            <strong>${escapeHtml(eventSummary)}</strong>
            ${transitionsHtml}
          </div>
          <button
            type="button"
            class="info-popover-btn"
            id="btn-overview-upcoming-info"
            popovertarget="overview-upcoming-popover"
            aria-label="View upcoming entries by account"
          >ⓘ</button>
          <div
            id="overview-upcoming-popover"
            popover="auto"
            class="eb-popover"
            role="dialog"
            aria-label="Upcoming register entries by account"
          >
            <strong>Upcoming Register Entries</strong>
            <p class="field-hint" style="margin-top:0.25rem;">Balances above reflect posted entries through ${escapeHtml(
              upcoming.as_of_date || todayIsoLocal()
            )}. Future-dated entries take effect on their posted date:</p>
            <div class="app-freshness-list">${affectedRowsHtml}</div>
            <div class="upcoming-popover-footer">
              <button type="button" class="btn-link" id="btn-overview-goto-upcoming-accounts">View in Accounts →</button>
            </div>
          </div>
        </div>`;
    }

    const alloc = wData.overall_allocation || {};
    const stockPct = Math.max(0, Number(alloc.stock_pct || 0));
    const bondPct = Math.max(0, Number(alloc.bond_pct || 0));
    const cashPct = Math.max(0, Number(alloc.cash_pct || 0));
    const liquidSlices = [
      { label: "Stocks", value: stockPct, color: ac.stock, displayValue: fmtPct(stockPct, 1) },
      { label: "Bonds", value: bondPct, color: ac.bond, displayValue: fmtPct(bondPct, 1) },
      { label: "Cash", value: cashPct, color: ac.cash, displayValue: fmtPct(cashPct, 1) },
    ];

    const basisHint =
      taxableBal > 0.005
        ? `<div class="field-hint" style="text-align:center;">Taxable cost basis: ${fmtPct(
            wData.taxable_basis_pct || 0,
            1
          )} (${fmtCurrency(wData.taxable_basis_total || 0)})</div>`
        : "";

    const bodyHtml = `
      ${renderThreeMinuteQuickStartHtml()}
      <div class="donut-card-grid">
        <div class="donut-panel">
          <div class="sub-card-head"><h3>Tax Buckets</h3></div>
          <div class="donut-ring-wrap">
            <div
              id="overview-networth-donut"
              class="eb-donut"
              data-donut="net-worth"
              role="img"
              aria-label="Positive assets by tax bucket totaling ${fmtCurrency(grossAssets)}"
            >${buildDonutSvg(nwSlices, sem.track_bg, donutHole)}</div>
            <div class="donut-center">
              <span class="donut-center-value ${totalNw < 0 ? "text-red" : ""}" id="overview-networth-total">${fmtCurrency(
      totalNw
    )}</span>
              <span class="donut-center-label">Total Net Worth</span>
            </div>
          </div>
          ${debtPillHtml}
          ${buildSwatchLegendHtml(nwSlices)}
          ${basisHint}
        </div>
        <div class="donut-panel">
          <div class="sub-card-head"><h3>Liquid Asset Mix</h3></div>
          <div class="donut-ring-wrap">
            <div
              id="overview-liquid-donut"
              class="eb-donut"
              data-donut="liquid-mix"
              role="img"
              aria-label="Liquid portfolio asset mix"
            >${buildDonutSvg(liquidSlices, sem.track_bg, donutHole)}</div>
            <div class="donut-center">
              <span class="donut-center-value" id="overview-liquid-total">${fmtCurrency(liquidNw)}</span>
              <span class="donut-center-label">Liquid Portfolio</span>
            </div>
          </div>
          ${buildSwatchLegendHtml(liquidSlices)}
        </div>
      </div>
      ${upcomingStripHtml}
    `;

    return renderWidgetCard({
      widgetId: "net_worth_buckets",
      title: "Net Worth & Asset Mix",
      bodyHtml,
    });
  }

  function renderCashFlowRunRateCard(state) {
    const wData = state?.widgets?.cash_flow_run_rate || {};
    const cfg = WC.viz();
    const cf = cfg.cash_flow || {};
    const tb = cfg.tax_buckets || {};
    const sem = cfg.semantic || {};
    const donutHole = cfg.charts?.donut_hole || 0.62;

    const cfSource = String(wData.cash_flow_source || "register_12m");
    const regMos = Number(wData.register_history_months ?? 0);
    const threshMos = Number(wData.bootstrap_threshold_months ?? 12);
    const annFactor = Number(wData.annualization_factor ?? 1);
    const coreSpend = Number(wData.core_annual_spend || 0);
    const essential = Number(wData.essential_spend || 0);
    const discretionary = Number(wData.discretionary_spend || 0);
    const bigSetAside = Number(wData.amortized_capex_annual || 0);
    const ongoingDelta = Number(wData.active_ongoing_spend_delta || 0);
    const excludedSpikes = Number(wData.excluded_capex_spikes_12m || 0);
    const normSpend = Number(wData.true_normalized_annual_run_rate || 0);
    const committedLoanTransfers = Number(
      wData.debt_service_12m?.committed_loan_transfers_12m || 0
    );
    const totalCommittedOutlay = normSpend + committedLoanTransfers;

    const inflow = wData.inflow_breakdown || {};
    const earned = Number(inflow.earned_income || 0);
    const ssPen = Number(inflow.ss_and_pension_income || 0);
    const taxYield = Number(inflow.taxable_yield_income || 0);
    const totalInflows = Number(wData.effective_annual_income || 0);

    const showSavings = Boolean(wData.show_savings_rate);
    const annSavings = Number(wData.annual_savings || 0);
    const netDrawdown = Number(wData.net_portfolio_drawdown || 0);
    const yieldUsed = Number(wData.portfolio_yield_used_dollars || 0);
    const swrTargetVal = Number(wData.swr_target_pct || 4.0);

    const runRateSlices = [
      { label: "Essential", value: Math.max(0, essential), color: cf.essential, displayValue: fmtCurrency(essential) },
      { label: "Discretionary", value: Math.max(0, discretionary), color: cf.discretionary, displayValue: fmtCurrency(discretionary) },
      { label: "Big-item set-aside", value: Math.max(0, bigSetAside), color: cf.big_item_set_aside, displayValue: fmtCurrency(bigSetAside) },
      { label: "Ongoing additions", value: Math.max(0, ongoingDelta), color: cf.ongoing_additions, displayValue: fmtCurrency(ongoingDelta) },
    ];
    if (committedLoanTransfers > 0.005) {
      runRateSlices.push({
        label: "Debt service (loans)",
        value: Math.max(0, committedLoanTransfers),
        color: tb.liabilities,
        displayValue: fmtCurrency(committedLoanTransfers),
      });
    }
    if (showSavings && annSavings > 0.005) {
      runRateSlices.push({
        label: "Net savings",
        value: annSavings,
        color: cf.net_savings,
        displayValue: fmtCurrency(annSavings),
      });
    }

    const centerVal = showSavings
      ? fmtPct(wData.savings_rate_pct, 1)
      : fmtPct(wData.net_withdrawal_rate_pct, 1);
    const centerLbl = showSavings ? "Savings Rate" : "Withdrawal Rate";
    const centerColorCls = showSavings
      ? "text-green"
      : Number(wData.net_withdrawal_rate_pct || 0) <= swrTargetVal
      ? "text-green"
      : "text-amber";

    const cardTitle = showSavings
      ? "Income, Spending & Savings"
      : "Annual Budget & Withdrawal Rate";

    const popoverHtml = `
      <button
        type="button"
        class="info-popover-btn"
        id="btn-overview-run-rate-info"
        popovertarget="overview-run-rate-popover"
        aria-label="How income, spending, savings, and withdrawal rates are calculated"
      >ⓘ</button>
      <div
        id="overview-run-rate-popover"
        popover="auto"
        class="eb-popover"
        role="dialog"
        aria-label="Normalized annual budget and rate calculation"
      >
        <strong>Income, Spending &amp; Rate Calculation</strong>
        <p style="margin-top:0.35rem;">
          ${
            cfSource === "starting_estimates"
              ? `Using temporary Starting Estimates (${regMos.toFixed(
                  1
                )} of ${threshMos} mos in register; ${fmtCurrency(coreSpend)}/yr core living expenses) until your register reaches ${threshMos} months.`
              : cfSource === "register_annualized"
              ? `Annualized from ${regMos.toFixed(
                  1
                )} months of register entries (${annFactor.toFixed(2)}× scale; ${fmtCurrency(
                  coreSpend
                )}/yr core living expenses).`
              : `Using last 12 months of core register expenses (${fmtCurrency(
                  wData.auto_derived_core_spend
                )}/yr).`
          }
          The annualized big-purchases reserve smooths upcoming multi-year replacements into a steady yearly savings allowance rather than counting future due years twice, while Retirement Projections subtract temporary loan payments that end before retirement and schedule actual due-year purchases. In Retirement budget settings on Settings apply strictly from retirement onward.
        </p>
        <p style="margin-top:0.35rem;">
          <strong>When working with earned income:</strong> Shows <strong>Savings Rate</strong> ((recurring inflows − normalized spending) ÷ recurring inflows) and how recurring income splits across <strong>Essential</strong>, <strong>Discretionary</strong>, <strong>Big-item set-aside</strong>, and <strong>Net savings</strong>.
        </p>
        <p style="margin-top:0.35rem;">
          <strong>When retired (or $0 salary income):</strong> Shows <strong>Withdrawal Rate</strong> (net portfolio funding ÷ liquid portfolio compared against your target withdrawal rate), counting Social Security, pensions, and taxable dividends and interest before drawing principal.
        </p>
        <div class="app-freshness-list">
          <div class="app-freshness-row"><span>Core living expenses</span><strong>${fmtCurrency(coreSpend)}/yr</strong></div>
          <div class="app-freshness-row"><span>Annualized big-purchases reserve</span><strong>${fmtCurrency(bigSetAside)}/yr</strong></div>${
            Math.abs(ongoingDelta) >= 0.5
              ? `<div class="app-freshness-row"><span>Ongoing purchase changes</span><strong>${fmtSignedCurrency(ongoingDelta)}/yr</strong></div>`
              : ""
          }${
            committedLoanTransfers >= 0.5
              ? `<div class="app-freshness-row"><span>Committed loan payments</span><strong>${fmtCurrency(committedLoanTransfers)}/yr</strong></div>`
              : ""
          }
          <div class="app-freshness-row"><span>Normalized annual outflows</span><strong>${fmtCurrency(totalCommittedOutlay)}/yr</strong></div>
        </div>${
          excludedSpikes >= 0.5
            ? `<p class="field-hint" style="margin-top:0.4rem;">Excluded 12-month one-time spikes: ${fmtCurrency(excludedSpikes)} (not added above).</p>`
            : ""
        }
      </div>
    `;

    const fundingLine = showSavings
      ? `<div class="app-freshness-row">
          <span>Annual recurring inflows (${fmtCurrency(annSavings)}/yr saved)</span>
          <strong class="text-green">${fmtCurrency(totalInflows)}/yr</strong>
        </div>`
      : `<div class="app-freshness-row">
          <span>Portfolio funding (${fmtCurrency(yieldUsed)} yield + ${fmtCurrency(netDrawdown)} principal · target ${fmtPct(
          swrTargetVal,
          1
        )})</span>
          <strong>${fmtCurrency(wData.portfolio_funding_dollars)}/yr</strong>
        </div>`;

    const cushion = wData.checking_cushion || {};
    let cushionRowHtml = "";
    if (cushion.has_checking_account) {
      const chkCash = Number(cushion.checking_cash_dollars || 0);
      const meanOut = Number(cushion.monthly_outflow_mean || 0);
      const stdOut = Number(cushion.monthly_outflow_std || 0);
      const peakOut = Number(cushion.peak_monthly_outflow || 0);
      const actMos = Number(cushion.active_months_count || 0);
      const targetBuf = Number(cushion.target_cushion_dollars || 0);
      const mosCov = cushion.months_covered;
      const gapOrSurplus = Number(cushion.cushion_surplus_or_gap || 0);
      const mosCovText =
        mosCov !== null && mosCov !== undefined
          ? `${Number(mosCov).toFixed(1)} mos covered`
          : "No monthly outflows yet";
      const statusBadge =
        targetBuf > 0.5
          ? gapOrSurplus >= 0
            ? `<span class="badge-green">Target ${fmtCurrency(targetBuf)}</span>`
            : `<span class="badge-amber">Target ${fmtCurrency(targetBuf)}</span>`
          : "";
      cushionRowHtml = `
        <div class="app-freshness-row cushion-summary-row" id="overview-checking-cushion-row">
          <span>
            Checking cushion
            <button
              type="button"
              class="info-popover-btn"
              id="btn-overview-cushion-info"
              popovertarget="overview-cushion-popover"
              aria-label="How checking cushion is calculated"
            >ⓘ</button>
          </span>
          <span>
            <strong>${fmtCurrency(chkCash)}</strong> · ${escapeHtml(mosCovText)} ${statusBadge}
          </span>
        </div>
        <div
          id="overview-cushion-popover"
          popover="auto"
          class="eb-popover"
          role="dialog"
          aria-label="Checking cushion breakdown"
        >
          <strong>Checking Cushion (μ + 2 × σ)</strong>
          <p style="margin-top:0.35rem;">
            Measured directly from your register outflows across ${actMos} active ${
        actMos === 1 ? "month" : "months"
      } so checking holds enough cash for an average month plus two standard deviations of seasonal or uneven bill spikes.
          </p>
          <div class="app-freshness-list">
            <div class="app-freshness-row"><span>Checking cash today</span><strong>${fmtCurrency(chkCash)}</strong></div>
            <div class="app-freshness-row"><span>Average monthly outflow (μ)</span><strong>${fmtCurrency(meanOut)}/mo</strong></div>
            <div class="app-freshness-row"><span>Monthly variation (σ)</span><strong>${fmtCurrency(stdOut)}/mo</strong></div>
            <div class="app-freshness-row"><span>Peak single month</span><strong>${fmtCurrency(peakOut)}</strong></div>
            <div class="app-freshness-row"><span>Modeled buffer (μ + 2 × σ)</span><strong>${fmtCurrency(targetBuf)}</strong></div>
          </div>
        </div>`;
    }

    let provenanceBannerHtml = "";
    if (cfSource === "starting_estimates") {
      provenanceBannerHtml = `
        <div class="cashflow-provenance-banner" data-cashflow-provenance="starting_estimates" role="status">
          <span><strong>Starting estimates (${regMos.toFixed(
            1
          )} of ${threshMos} mos in register)</strong> — used temporarily until your register reaches ${threshMos} months.</span>
          <div class="provenance-action-row">
            <button type="button" class="btn btn-sm" data-open-dialog="import-dialog">Import statements</button>
            <button type="button" class="btn btn-sm" data-goto-starting-estimates="true">Edit estimates</button>
          </div>
        </div>`;
    } else if (cfSource === "register_annualized") {
      provenanceBannerHtml = `
        <div class="cashflow-provenance-banner" data-cashflow-provenance="register_annualized" role="status">
          <span><strong>Annualized from ${regMos.toFixed(
            1
          )} mos of register entries</strong> (${annFactor.toFixed(2)}× scale until 12 months accumulate).</span>
        </div>`;
    }

    const mcPrompt = wData.missing_retirement_contrib_prompt;
    let missingWorkplacePromptHtml = "";
    if (mcPrompt && typeof mcPrompt === "object" && Array.isArray(mcPrompt.accounts) && mcPrompt.accounts.length > 0) {
      const firstAcctId = mcPrompt.accounts[0].account_id;
      missingWorkplacePromptHtml = `
        <div class="accounting-prompt-banner" data-accounting-prompt="missing-workplace-contributions" role="status">
          <span>${escapeHtml(mcPrompt.message)}</span>
          <div class="button-row">
            <button type="button" class="btn btn-sm" data-open-workplace-contrib="${firstAcctId}">Record contribution</button>
          </div>
        </div>`;
    }

    const windowLabelHtml =
      cfSource === "starting_estimates"
        ? `<span class="badge-amber">Starting estimates</span>`
        : cfSource === "register_annualized"
        ? `<span class="badge-amber">Annualized (${regMos.toFixed(1)} mos)</span>`
        : "Last 12m";

    const last12m = wData.sankey_by_period?.last_12m || {};
    const drillPeriodPrefix =
      cfSource !== "starting_estimates" && last12m.start_date && last12m.end_date
        ? `period:${last12m.start_date}|${last12m.end_date}|`
        : "";

    const bodyHtml = `
      ${provenanceBannerHtml}
      ${missingWorkplacePromptHtml}
      <div class="donut-panel">
        <div class="donut-ring-wrap">
          <div
            id="overview-runrate-donut"
            class="eb-donut"
            data-donut="run-rate"
            role="img"
            aria-label="Annual budget run-rate breakdown"
          >${buildDonutSvg(runRateSlices, sem.track_bg, donutHole)}</div>
          <div class="donut-center">
            <span class="donut-center-value ${centerColorCls}" id="overview-runrate-rate">${centerVal}</span>
            <span class="donut-center-label" id="overview-runrate-label">${centerLbl}</span>
          </div>
        </div>
        ${buildSwatchLegendHtml(runRateSlices)}
      </div>

      <div class="app-freshness-list" style="margin-top:0.25rem;">
        <div class="app-freshness-row" id="overview-core-living-row">
          <span>Core living expenses</span>
          <strong>${fmtCurrency(coreSpend)}/yr</strong>
        </div>
        <div class="app-freshness-row">
          <span>Normalized annual outflows</span>
          <strong>${fmtCurrency(totalCommittedOutlay)}/yr</strong>
        </div>
        <div class="app-freshness-row">
          <span>
            <button type="button" class="cashflow-drill-btn" data-drill-period="${escapeHtml(
              drillPeriodPrefix
            )}" data-drill-cashflow="bucket:essential">Essential ${fmtCurrency(
              essential
            )}</button> ·
            <button type="button" class="cashflow-drill-btn" data-drill-period="${escapeHtml(
              drillPeriodPrefix
            )}" data-drill-cashflow="bucket:discretionary">Discretionary ${fmtCurrency(
              discretionary
            )}</button>
          </span>
          <button
            type="button"
            class="btn btn-sm"
            id="btn-overview-big-purchases-link"
            data-goto-big-purchases="true"
          >Big Purchases &amp; Replacements →</button>
        </div>
        <div class="app-freshness-row">
          <span>
            <button type="button" class="cashflow-drill-btn" data-drill-period="${escapeHtml(
              drillPeriodPrefix
            )}" data-drill-cashflow="bucket:earned">Earned ${fmtCurrency(
              earned
            )}</button> ·
            <button type="button" class="cashflow-drill-btn" data-drill-period="${escapeHtml(
              drillPeriodPrefix
            )}" data-drill-cashflow="bucket:ss_pension">SS &amp; Pension ${fmtCurrency(
              ssPen
            )}</button> ·
            <button type="button" class="cashflow-drill-btn" data-drill-period="${escapeHtml(
              drillPeriodPrefix
            )}" data-drill-cashflow="bucket:taxable_yield">Yield ${fmtCurrency(
              taxYield
            )}</button>
          </span>
          <span>${windowLabelHtml}</span>
        </div>
        ${fundingLine}
        ${cushionRowHtml}
      </div>
    `;

    return renderWidgetCard({
      widgetId: "cash_flow_run_rate",
      title: cardTitle,
      headerHtml: popoverHtml,
      bodyHtml,
    });
  }

  function resolvePresetWindowDates(presetKey, state) {
    const byPeriod = state?.widgets?.cash_flow_run_rate?.sankey_by_period || {};
    if (presetKey === "12m" && byPeriod.last_12m?.start_date && byPeriod.last_12m?.end_date) {
      return {
        start: byPeriod.last_12m.start_date,
        end: byPeriod.last_12m.end_date,
      };
    }
    if (presetKey === "prior_yr" && byPeriod.last_calendar_year?.start_date && byPeriod.last_calendar_year?.end_date) {
      return {
        start: byPeriod.last_calendar_year.start_date,
        end: byPeriod.last_calendar_year.end_date,
      };
    }
    if (presetKey === "ytd" && byPeriod.ytd?.start_date && byPeriod.ytd?.end_date) {
      return {
        start: byPeriod.ytd.start_date,
        end: byPeriod.ytd.end_date,
      };
    }

    const todayStr = todayIsoLocal();
    const nowDt = new Date(todayStr + "T00:00:00Z");
    const yr = nowDt.getUTCFullYear();
    if (presetKey === "prior_yr") {
      return { start: `${yr - 1}-01-01`, end: `${yr - 1}-12-31` };
    }
    if (presetKey === "ytd") {
      return { start: `${yr}-01-01`, end: todayStr };
    }
    return { start: WC.domain.computeOneYearAgoStartIso(todayStr), end: todayStr };
  }

  function syncInitialSankeyState(state) {
    const byPeriod = state?.widgets?.cash_flow_run_rate?.sankey_by_period || {};
    const initial = byPeriod.last_12m || {};
    OVERVIEW_SANKEY_DATA = initial;
    const dates = resolvePresetWindowDates("12m", state);
    SANKEY_ACTIVE_PRESET = "12m";
    SANKEY_START_DATE = initial.start_date || dates.start;
    SANKEY_END_DATE = initial.end_date || dates.end;
  }

  function buildInMemorySankeyView(sankeyPayload, topN, categoryLevel = SANKEY_CATEGORY_LEVEL) {
    const p = sankeyPayload || {};
    const n = Math.min(50, Math.max(3, Math.round(Number(topN || 10))));
    const useRollup = categoryLevel === "top" && Array.isArray(p.rollup_categories);
    const allCats = useRollup
      ? p.rollup_categories
      : Array.isArray(p.categories)
      ? p.categories
      : [];
    const headCats = allCats.slice(0, n);
    const tailCats = allCats.slice(n);

    const destinations = headCats.map((item) => {
      const overDollars = Number(item.over_max_dollars || 0);
      const baseLabel = String(item.label || item.category_key || "");
      return {
        key: item.category_key,
        label: item.is_over_max
          ? `${baseLabel} (Over max +${fmtCurrency(overDollars)})`
          : baseLabel,
        base_label: baseLabel,
        amount: Number(item.amount || 0),
        spend_tier: item.spend_tier || "essential",
        annual_max_dollars: item.annual_max_dollars ?? null,
        over_max_dollars: overDollars,
        is_over_max: Boolean(item.is_over_max),
        filter_category: String(item.filter_category || item.category_key || ""),
        has_subcategories: Boolean(item.has_subcategories),
        subcategories: Array.isArray(item.subcategories) ? item.subcategories : [],
      };
    });

    if (tailCats.length > 0) {
      const otherAmt = tailCats.reduce((acc, x) => acc + Number(x.amount || 0), 0);
      const otherOver = tailCats.reduce((acc, x) => acc + Number(x.over_max_dollars || 0), 0);
      const baseOther = `Other (${tailCats.length} categories)`;
      destinations.push({
        key: "other_grouped",
        label: otherOver > 0 ? `${baseOther} (Over max +${fmtCurrency(otherOver)})` : baseOther,
        base_label: baseOther,
        amount: otherAmt,
        spend_tier: "mixed",
        annual_max_dollars: null,
        over_max_dollars: otherOver,
        is_over_max: otherOver > 0,
        filter_category: "",
      });
    }

    const taxesPaid = Number(p.taxes_paid || 0);
    if (taxesPaid > 0.005) {
      const serverTaxes =
        p.views?.["5"]?.destinations?.find((d) => d.key === "taxes") ||
        p.views?.["12"]?.destinations?.find((d) => d.key === "taxes") ||
        null;
      const taxOverDollars = Number(serverTaxes?.over_max_dollars || 0);
      const taxIsOver = Boolean(serverTaxes?.is_over_max);
      const taxAnnMax = serverTaxes?.annual_max_dollars ?? null;
      const taxBaseLabel = String(serverTaxes?.base_label || "Taxes");
      const taxLabel = taxIsOver
        ? String(serverTaxes?.label || `${taxBaseLabel} (Over max +${fmtCurrency(taxOverDollars)})`)
        : taxBaseLabel;
      destinations.push({
        key: "taxes",
        label: taxLabel,
        base_label: taxBaseLabel,
        amount: taxesPaid,
        spend_tier: String(serverTaxes?.spend_tier || "essential"),
        annual_max_dollars: taxAnnMax,
        over_max_dollars: taxOverDollars,
        is_over_max: taxIsOver,
        filter_category: "taxes",
      });
    }

    const serverLoan =
      p.views?.["5"]?.destinations?.find((d) => d.key === "loan_payments") ||
      p.views?.["12"]?.destinations?.find((d) => d.key === "loan_payments") ||
      null;
    const loanPayments = Number(p.loan_payments ?? serverLoan?.amount ?? 0);
    if (loanPayments > 0.005) {
      const loanBaseLabel = String(serverLoan?.base_label || "Loan Payments (Principal & P&I)");
      const loanLabel = String(serverLoan?.label || loanBaseLabel);
      destinations.push({
        key: "loan_payments",
        label: loanLabel,
        base_label: loanBaseLabel,
        amount: loanPayments,
        spend_tier: String(serverLoan?.spend_tier || "essential"),
        annual_max_dollars: null,
        over_max_dollars: 0,
        is_over_max: false,
        filter_category: String(serverLoan?.filter_category || ""),
      });
    }

    const netSavings = Number(p.net_savings || 0);
    if (netSavings > 0.005) {
      destinations.push({
        key: "net_savings",
        label: "Net Additions to Savings",
        base_label: "Net Additions to Savings",
        amount: netSavings,
        spend_tier: "savings",
        annual_max_dollars: null,
        over_max_dollars: 0,
        is_over_max: false,
        filter_category: "",
      });
    }

    return {
      sources: Array.isArray(p.sources) ? p.sources : [],
      destinations,
      hub_total: Number(p.hub_total || 0),
    };
  }

  function buildSankeyLegendHtml() {
    const vizCfg = WC.viz();
    const cf = vizCfg.cash_flow || {};
    const tb = vizCfg.tax_buckets || {};
    const legendItems = [
      { label: "Earned / Inflows", color: cf.earned_salary },
      { label: "Payroll Retirement", color: cf.external_retirement_contributions },
      { label: "SS & Pension", color: cf.social_security },
      { label: "Principal Draw", color: cf.principal_draw },
      { label: "Essential", color: cf.essential },
      { label: "Discretionary", color: cf.discretionary },
      { label: "Taxes", color: cf.taxes_paid },
      { label: "Loan Payments", color: tb.liabilities },
      { label: "Net Savings", color: cf.net_savings },
      { label: "Over Max Cap", color: cf.over_max },
      { label: "Other Grouped", color: cf.other_grouped },
    ];
    return `
      <div class="sankey-legend" data-sankey-legend="true" aria-label="Cash flow color legend">
        ${legendItems
          .map(
            (it) => `
          <span class="sankey-legend-item">
            <span class="sankey-legend-swatch" style="background:${escapeHtml(it.color)};"></span>
            <span>${escapeHtml(it.label)}</span>
          </span>`
          )
          .join("")}
      </div>`;
  }

  function getTopPayeesPeriodLabel(state) {
    if (SANKEY_ACTIVE_PRESET === "custom") {
      if (SANKEY_START_DATE && SANKEY_END_DATE) {
        return `${SANKEY_START_DATE} to ${SANKEY_END_DATE}`;
      }
      return String(OVERVIEW_SANKEY_DATA?.period_label || "Custom range");
    }
    if (SANKEY_ACTIVE_PRESET === "ytd") {
      return "Year to date";
    }
    if (SANKEY_ACTIVE_PRESET === "prior_yr") {
      return String(
        OVERVIEW_SANKEY_DATA?.period_label ||
          state?.widgets?.cash_flow_run_rate?.sankey_by_period?.last_calendar_year?.period_label ||
          "Prior calendar year"
      );
    }
    return String(
      OVERVIEW_SANKEY_DATA?.period_label ||
        state?.widgets?.cash_flow_run_rate?.sankey_by_period?.last_12m?.period_label ||
        "Last 12 months"
    );
  }

  function buildTopPayeesRowsHtml(state) {
    let list;
    if (SANKEY_ACTIVE_PRESET === "custom" && Array.isArray(OVERVIEW_SANKEY_DATA?.top_payees)) {
      list = OVERVIEW_SANKEY_DATA.top_payees;
    } else {
      const tp = state?.widgets?.cash_flow_run_rate?.top_payees || {};
      const periodKey =
        SANKEY_ACTIVE_PRESET === "ytd"
          ? "ytd"
          : SANKEY_ACTIVE_PRESET === "prior_yr"
          ? "last_calendar_year"
          : "last_12m";
      list = Array.isArray(tp[periodKey])
        ? tp[periodKey]
        : Array.isArray(tp.last_12m)
        ? tp.last_12m
        : [];
    }
    if (list.length === 0) {
      return `<tr><td colspan="5">No payee spending recorded in this period yet.</td></tr>`;
    }
    return list
      .slice(0, 10)
      .map((item) => {
        const payee = String(item.payee || "");
        const catLbl = String(item.primary_category_label || item.primary_category || "Essential");
        const txCnt = Number(item.tx_count || 0);
        const sharePct = Number(item.share_of_spend_pct || 0);
        const spend = Number(item.spend_dollars || 0);
        return `
          <tr>
            <th scope="row">
              <button
                type="button"
                class="cashflow-drill-btn"
                data-drill-payee="${escapeHtml(payee)}"
              >${escapeHtml(payee)}</button>
            </th>
            <td>${escapeHtml(catLbl)}</td>
            <td class="num-col">${txCnt}</td>
            <td class="num-col">${fmtPct(sharePct, 1)}</td>
            <td class="num-col"><strong>${fmtCurrency(spend)}</strong></td>
          </tr>`;
      })
      .join("");
  }

  function renderCashFlowSankeyCard(state) {
    const curPeriod = OVERVIEW_SANKEY_DATA || state?.widgets?.cash_flow_run_rate?.sankey_by_period?.last_12m || {};
    const overCnt = Number(curPeriod.over_max_count || 0);
    const overBadgeHtml =
      overCnt > 0
        ? `<span class="badge-red" id="sankey-over-cap-badge">${overCnt} categor${overCnt === 1 ? "y" : "ies"} over max cap</span>`
        : `<span class="badge-green" id="sankey-over-cap-badge">Within category caps</span>`;

    const presetBtn = (id, label) => {
      const active = SANKEY_ACTIVE_PRESET === id;
      return `<button type="button" class="pill-btn ${active ? "is-active" : ""}" data-sankey-preset="${id}" aria-pressed="${
        active ? "true" : "false"
      }">${label}</button>`;
    };

    const catLevelBtn = (id, label) => {
      const active = SANKEY_CATEGORY_LEVEL === id;
      return `<button type="button" class="pill-btn ${
        active ? "is-active" : ""
      }" data-sankey-cat-level="${id}" aria-pressed="${
        active ? "true" : "false"
      }">${label}</button>`;
    };

    const viewPill = (id, label) => {
      const active = CASHFLOW_ACTIVE_VIEW === id;
      return `<button type="button" class="pill-btn ${
        active ? "is-active" : ""
      }" data-cashflow-view="${id}" aria-pressed="${active ? "true" : "false"}">${label}</button>`;
    };

    const granPill = (id, label) => {
      const active = CASHFLOW_BARS_GRANULARITY === id;
      return `<button type="button" class="pill-btn ${
        active ? "is-active" : ""
      }" data-cashflow-granularity="${id}" aria-pressed="${
        active ? "true" : "false"
      }">${label}</button>`;
    };

    const barsModePill = (id, label) => {
      const active = CASHFLOW_BARS_MODE === id;
      return `<button type="button" class="pill-btn ${
        active ? "is-active" : ""
      }" data-cashflow-bars-mode="${id}" aria-pressed="${
        active ? "true" : "false"
      }">${label}</button>`;
    };

    return `
      <article class="widget-card is-wide" data-widget-id="cash_flow_sankey">
        <header>
          <div>
            <h2>Cash Flow</h2>
            <p class="field-hint">Where money comes from, where it goes, and how monthly or yearly spending shifts over time. Click any flow, bar, or payee to inspect matching entries on Accounts.</p>
          </div>
          <div class="cashflow-view-header">
            <div class="pill-group" role="group" aria-label="Cash flow visualization view">
              ${viewPill("sankey", "Flow Diagram")}
              ${viewPill("bars", "Over Time")}
            </div>
            ${overBadgeHtml}
            <span class="field-hint" id="sankey-totals-summary">Inflows ${fmtCurrency(
              curPeriod.total_inflows
            )} · Outflows ${fmtCurrency(curPeriod.total_outflows)}</span>
          </div>
        </header>
        <div id="overview-sankey-panel" style="display:grid;gap:0.65rem;min-inline-size:0;" ${
          CASHFLOW_ACTIVE_VIEW === "sankey" ? "" : "hidden"
        }>
          <div class="chart-toolbar">
            <search class="chart-controls-inline" aria-label="Filter cash flow diagram">
              <div class="pill-group" role="group" aria-label="Cash-flow period presets">
                ${presetBtn("12m", "12M")}
                ${presetBtn("prior_yr", "Prior Yr")}
                ${presetBtn("ytd", "YTD")}
              </div>
              <div class="pill-group" role="group" aria-label="Cash-flow category level">
                ${catLevelBtn("top", "Top-level")}
                ${catLevelBtn("sub", "Subcategories")}
              </div>
              <label class="inline-control">
                From
                <input type="date" id="sankey-start-date" value="${escapeHtml(SANKEY_START_DATE)}" aria-label="Cash flow from date">
              </label>
              <label class="inline-control">
                To
                <input type="date" id="sankey-end-date" value="${escapeHtml(SANKEY_END_DATE)}" aria-label="Cash flow to date">
              </label>
              <label class="inline-control">
                Top N
                <input type="number" id="sankey-topn-input" ${WC.bounds.attrs(
                  "sankey_top_n"
                )} value="${SANKEY_TOPN}" aria-label="Top N categories">
              </label>
            </search>
            <div class="button-row">
              <button type="button" class="btn btn-sm" id="btn-sankey-manage-categories" data-open-category-rules="true">Set category caps</button>
            </div>
          </div>
          <div id="overview-sankey-chart" class="plotly-sankey-host" role="img" aria-label="Cash flow Sankey diagram"></div>
          ${buildSankeyLegendHtml()}
        </div>
        <div id="overview-cashflow-bars-panel" class="cashflow-bars-grid" ${
          CASHFLOW_ACTIVE_VIEW === "bars" ? "" : "hidden"
        }>
          <div class="chart-toolbar">
            <search class="chart-controls-inline" aria-label="Filter cash flow bars">
              <div class="pill-group" role="group" aria-label="Cash-flow time granularity">
                ${granPill("monthly", "Monthly")}
                ${granPill("quarterly", "Quarterly")}
                ${granPill("annual", "Annual YoY")}
              </div>
              <div class="pill-group" role="group" aria-label="Cash-flow bar breakdown">
                ${barsModePill("spending", "Category Spending")}
                ${barsModePill("income_vs_spend", "Income vs. Spending")}
              </div>
            </search>
            <div class="button-row">
              <button type="button" class="btn btn-sm" id="btn-bars-manage-categories" data-open-category-rules="true">Set category caps</button>
            </div>
          </div>
          <div id="overview-cashflow-bars-chart" class="cashflow-bars-host" role="img" aria-label="Cash flow over time bar chart"></div>
          <div class="top-payees-table-wrap">
            <div class="sub-card-head">
              <h3>Top Payees</h3>
              <div class="pill-group" role="group" aria-label="Top payees period">
                ${presetBtn("12m", "12M")}
                ${presetBtn("prior_yr", "Prior Yr")}
                ${presetBtn("ytd", "YTD")}
              </div>
              <span class="field-hint" id="overview-top-payees-period-hint">${escapeHtml(
                getTopPayeesPeriodLabel(state)
              )}</span>
              <span class="field-hint">Click a payee to filter register entries</span>
            </div>
            <div tabindex="0" role="region" aria-label="Top spending payees" class="table-wrapper">
              <table class="data-table">
                <thead>
                  <tr>
                    <th scope="col">Payee</th>
                    <th scope="col">Primary Category</th>
                    <th scope="col" class="num-col">Entries</th>
                    <th scope="col" class="num-col">Share</th>
                    <th scope="col" class="num-col">Spend</th>
                  </tr>
                </thead>
                <tbody id="overview-top-payees-tbody">${buildTopPayeesRowsHtml(state)}</tbody>
              </table>
            </div>
          </div>
        </div>
      </article>
    `;
  }

  function updateSankeyHeaderSummaryDom() {
    const p = OVERVIEW_SANKEY_DATA || {};
    const badge = document.getElementById("sankey-over-cap-badge");
    if (badge) {
      const overCnt = Number(p.over_max_count || 0);
      badge.className = overCnt > 0 ? "badge-red" : "badge-green";
      badge.textContent =
        overCnt > 0
          ? `${overCnt} categor${overCnt === 1 ? "y" : "ies"} over max cap`
          : "Within category caps";
    }
    const totEl = document.getElementById("sankey-totals-summary");
    if (totEl) {
      totEl.textContent = `Inflows ${fmtCurrency(p.total_inflows)} · Outflows ${fmtCurrency(p.total_outflows)}`;
    }
    const tpHint = document.getElementById("overview-top-payees-period-hint");
    if (tpHint) {
      tpHint.textContent = getTopPayeesPeriodLabel(WC.state.payload);
    }
    document.querySelectorAll("[data-sankey-preset]").forEach((btn) => {
      const active = btn.getAttribute("data-sankey-preset") === SANKEY_ACTIVE_PRESET;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    document.querySelectorAll("[data-sankey-cat-level]").forEach((btn) => {
      const active = btn.getAttribute("data-sankey-cat-level") === SANKEY_CATEGORY_LEVEL;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  function mountCashFlowSankeyChart() {
    const hostEl = document.getElementById("overview-sankey-chart");
    if (!hostEl) return;

    const periodObj =
      OVERVIEW_SANKEY_DATA ||
      WC.state.payload?.widgets?.cash_flow_run_rate?.sankey_by_period?.last_12m ||
      {};
    const view = buildInMemorySankeyView(periodObj, SANKEY_TOPN, SANKEY_CATEGORY_LEVEL);
    const sources = view.sources || [];
    const destinations = view.destinations || [];

    if ((sources.length === 0 && destinations.length === 0) || Number(view.hub_total || 0) <= 0.005) {
      if (hostEl._fullLayout && window.Plotly && typeof window.Plotly.purge === "function") {
        window.Plotly.purge(hostEl);
      }
      hostEl.__sankeyClickBound = false;
      hostEl.innerHTML =
        '<p class="field-hint" style="padding:1rem;">No cash inflows or category spending recorded in this date window yet.</p>';
      return;
    }

    if (!window.Plotly || typeof window.Plotly.react !== "function") {
      return;
    }

    const cfg = WC.viz();
    const cf = cfg.cash_flow || {};
    const tb = cfg.tax_buckets || {};
    const sem = cfg.semantic || {};
    const coneCfg = cfg.wealth_cone || {};
    const chartCfg = cfg.charts || {};
    const linkAlpha = Number(chartCfg.sankey_link_alpha ?? 0.28);
    const overCapAlpha = Number(chartCfg.sankey_over_cap_alpha ?? 0.46);
    const compactBreakpoint = Number(chartCfg.compact_breakpoint_px || 520);

    const srcColors = {
      earned_salary: cf.earned_salary,
      external_retirement_contributions: cf.external_retirement_contributions,
      social_security: cf.social_security,
      pension: cf.pension,
      taxable_yield: cf.taxable_yield,
      other_inflows: cf.other_inflows,
      principal_draw: cf.principal_draw,
    };

    const nodeLabels = [];
    const nodeColors = [];
    const nodeCustomData = [];

    const formatDestHoverNote = (d) => {
      const maxSuffix =
        d.annual_max_dollars !== null && d.annual_max_dollars !== undefined
          ? ` · Cap ${fmtCurrency(d.annual_max_dollars)}${
              d.is_over_max ? ` (+${fmtCurrency(d.over_max_dollars)} over)` : ""
            }`
          : "";
      let subSuffix = "";
      if (Array.isArray(d.subcategories) && d.subcategories.length > 0) {
        const shownSubs = d.subcategories
          .slice(0, 5)
          .map(
            (sc) =>
              `${escapePlotlyText(sc.label || sc.category_key)} ${fmtCurrency(sc.amount)}`
          );
        const moreSubs = d.subcategories.length > 5 ? " · …" : "";
        subSuffix = `<br>Subcategories: ${shownSubs.join(" · ")}${moreSubs}`;
      }
      return `${escapePlotlyText(d.base_label || d.label)}: ${fmtCurrency(d.amount)}${maxSuffix}${subSuffix}`;
    };

    sources.forEach((s) => {
      nodeLabels.push(`${escapePlotlyText(s.label)} (${fmtCurrency(s.amount)})`);
      nodeColors.push(srcColors[s.key] || cf.taxable_yield);
      nodeCustomData.push({
        filter_category: s.filter_category || "",
        is_over_max: false,
        hover_note: `${escapePlotlyText(s.label)}: ${fmtCurrency(s.amount)}`,
      });
    });

    const hubIndex = nodeLabels.length;
    nodeLabels.push(`Total Cash Flow (${fmtCurrency(view.hub_total)})`);
    nodeColors.push(cf.hub);
    nodeCustomData.push({
      filter_category: "",
      is_over_max: false,
      hover_note: `Total Cash Flow: ${fmtCurrency(view.hub_total)}`,
    });

    const destNodeColors = [];
    destinations.forEach((d) => {
      nodeLabels.push(`${escapePlotlyText(d.label)} (${fmtCurrency(d.amount)})`);
      let dColor = cf.essential;
      if (d.is_over_max) {
        dColor = cf.over_max;
      } else if (d.key === "net_savings") {
        dColor = cf.net_savings;
      } else if (d.key === "taxes") {
        dColor = cf.taxes_paid;
      } else if (d.key === "loan_payments") {
        dColor = tb.liabilities || cf.taxes_paid;
      } else if (d.key === "other_grouped") {
        dColor = cf.other_grouped;
      } else if (d.spend_tier === "discretionary") {
        dColor = cf.discretionary;
      }
      destNodeColors.push(dColor);
      nodeColors.push(dColor);
      nodeCustomData.push({
        filter_category: d.filter_category || "",
        is_over_max: Boolean(d.is_over_max),
        annual_max_dollars: d.annual_max_dollars,
        over_max_dollars: d.over_max_dollars,
        hover_note: formatDestHoverNote(d),
      });
    });

    const linkSources = [];
    const linkTargets = [];
    const linkValues = [];
    const linkColors = [];
    const linkCustomData = [];

    sources.forEach((s, sIdx) => {
      const sColor = srcColors[s.key] || cf.taxable_yield;
      linkSources.push(sIdx);
      linkTargets.push(hubIndex);
      linkValues.push(Number(s.amount || 0));
      linkColors.push(WC.rgba(sColor, linkAlpha));
      linkCustomData.push({
        filter_category: s.filter_category || "",
        hover_note: `${escapePlotlyText(s.label)}: ${fmtCurrency(s.amount)}`,
      });
    });

    destinations.forEach((d, dOffset) => {
      const targetIdx = hubIndex + 1 + dOffset;
      const dColor = destNodeColors[dOffset] || cf.essential;
      linkSources.push(hubIndex);
      linkTargets.push(targetIdx);
      linkValues.push(Number(d.amount || 0));
      linkColors.push(WC.rgba(dColor, d.is_over_max ? overCapAlpha : linkAlpha));
      linkCustomData.push({
        filter_category: d.filter_category || "",
        hover_note: formatDestHoverNote(d),
      });
    });

    const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < compactBreakpoint;
    const trace = {
      type: "sankey",
      arrangement: "snap",
      node: {
        pad: isCompact ? 10 : 14,
        thickness: isCompact ? 14 : 18,
        line: { color: sem.surface, width: 1 },
        label: nodeLabels,
        color: nodeColors,
        customdata: nodeCustomData,
        hovertemplate: "%{customdata.hover_note}<extra></extra>",
      },
      link: {
        source: linkSources,
        target: linkTargets,
        value: linkValues,
        color: linkColors,
        customdata: linkCustomData,
        hovertemplate: "%{customdata.hover_note}<extra></extra>",
      },
    };

    const layout = {
      margin: isCompact ? { l: 4, r: 4, t: 10, b: 10 } : { l: 10, r: 10, t: 12, b: 12 },
      height: isCompact ? 330 : 350,
      paper_bgcolor: coneCfg.paper_bgcolor,
      font: {
        size: isCompact ? Number(chartCfg.font_size_compact || 10) : Number(chartCfg.font_size_desktop || 11) + 1,
        color: sem.text_main,
      },
    };

    if (!hostEl._fullLayout) {
      hostEl.innerHTML = "";
    }
    window.Plotly.react(hostEl, [trace], WC.charts.withBrandStamp(layout, { sankey: true }), {
      responsive: true,
      displayModeBar: false,
    });

    if (typeof hostEl.removeAllListeners === "function") {
      hostEl.removeAllListeners("plotly_click");
      hostEl.__sankeyClickBound = false;
    }
    if (typeof hostEl.on === "function" && !hostEl.__sankeyClickBound) {
      hostEl.__sankeyClickBound = true;
      hostEl.on("plotly_click", (evt) => {
        const pt = evt && evt.points && evt.points[0];
        if (!pt) return;
        const fcat = pt.customdata && pt.customdata.filter_category;
        if (fcat) {
          const { start: sStart, end: sEnd } = overviewSankeyDateBounds();
          if (sStart || sEnd) {
            drillToRegisterFilter(`period:${sStart}|${sEnd}|${fcat}`);
          } else {
            drillToRegisterFilter(fcat);
          }
        }
      });
    }
  }

  function overviewSankeyDateBounds() {
    const byPeriod = WC.state.payload?.widgets?.cash_flow_run_rate?.sankey_by_period || {};
    if (SANKEY_ACTIVE_PRESET === "custom") {
      return {
        start: String(SANKEY_START_DATE || OVERVIEW_SANKEY_DATA?.start_date || "").slice(0, 10),
        end: String(SANKEY_END_DATE || OVERVIEW_SANKEY_DATA?.end_date || "").slice(0, 10),
      };
    }
    const pKey =
      SANKEY_ACTIVE_PRESET === "ytd"
        ? "ytd"
        : SANKEY_ACTIVE_PRESET === "prior_yr"
        ? "last_calendar_year"
        : "last_12m";
    const periodObj = OVERVIEW_SANKEY_DATA || byPeriod[pKey] || {};
    return {
      start: String(periodObj.start_date || SANKEY_START_DATE || "").slice(0, 10),
      end: String(periodObj.end_date || SANKEY_END_DATE || "").slice(0, 10),
    };
  }

  async function fetchSankeyForWindow(startDate, endDate) {
    if (!startDate || !endDate) return;
    if (startDate > endDate) {
      showNotice("Start date cannot be after end date.", true);
      return;
    }
    const seq = ++SANKEY_FETCH_SEQ;
    const url = `/api/overview/sankey?start_date=${encodeURIComponent(
      startDate
    )}&end_date=${encodeURIComponent(endDate)}`;
    const res = await WC.api.request(url);
    if (seq !== SANKEY_FETCH_SEQ) return;
    OVERVIEW_SANKEY_DATA = res;
    SANKEY_START_DATE = res.start_date || startDate;
    SANKEY_END_DATE = res.end_date || endDate;
    const startEl = document.getElementById("sankey-start-date");
    const endEl = document.getElementById("sankey-end-date");
    if (startEl) startEl.value = SANKEY_START_DATE;
    if (endEl) endEl.value = SANKEY_END_DATE;
    updateSankeyHeaderSummaryDom();
    const tpTbody = document.getElementById("overview-top-payees-tbody");
    if (tpTbody && WC.state.payload) {
      tpTbody.innerHTML = buildTopPayeesRowsHtml(WC.state.payload);
    }
    mountCashFlowSankeyChart();
  }

  function updateCashFlowViewToolbarDom() {
    const sankeyPanel = document.getElementById("overview-sankey-panel");
    const barsPanel = document.getElementById("overview-cashflow-bars-panel");
    if (sankeyPanel) sankeyPanel.hidden = CASHFLOW_ACTIVE_VIEW !== "sankey";
    if (barsPanel) barsPanel.hidden = CASHFLOW_ACTIVE_VIEW !== "bars";

    document.querySelectorAll("[data-cashflow-view]").forEach((btn) => {
      const act = btn.getAttribute("data-cashflow-view") === CASHFLOW_ACTIVE_VIEW;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", act ? "true" : "false");
    });
    document.querySelectorAll("[data-cashflow-granularity]").forEach((btn) => {
      const act = btn.getAttribute("data-cashflow-granularity") === CASHFLOW_BARS_GRANULARITY;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", act ? "true" : "false");
    });
    document.querySelectorAll("[data-cashflow-bars-mode]").forEach((btn) => {
      const act = btn.getAttribute("data-cashflow-bars-mode") === CASHFLOW_BARS_MODE;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", act ? "true" : "false");
    });
  }

  function mountCashFlowBarsChart() {
    const hostEl = document.getElementById("overview-cashflow-bars-chart");
    if (!hostEl) return;

    const ts = WC.state.payload?.widgets?.cash_flow_run_rate?.cash_flow_timeseries || {};
    const bucketsRaw = Array.isArray(ts[CASHFLOW_BARS_GRANULARITY])
      ? ts[CASHFLOW_BARS_GRANULARITY]
      : [];
    const activeBuckets = bucketsRaw.filter(
      (b) =>
        Number(b.total_inflows || 0) > 0.005 ||
        Number(b.total_spending || 0) > 0.005 ||
        Number(b.taxes_paid || 0) > 0.005 ||
        Number(b.loan_payments || 0) > 0.005
    );
    const buckets = activeBuckets.length > 0 ? bucketsRaw : [];

    if (buckets.length === 0) {
      if (hostEl._fullLayout && window.Plotly && typeof window.Plotly.purge === "function") {
        window.Plotly.purge(hostEl);
      }
      hostEl.__barsClickBound = false;
      hostEl.innerHTML =
        '<p class="field-hint" style="padding:1rem;">No cash inflows or category spending recorded yet to plot over time.</p>';
      return;
    }

    if (!window.Plotly || typeof window.Plotly.react !== "function") {
      return;
    }

    const cfg = WC.viz();
    const cf = cfg.cash_flow || {};
    const tb = cfg.tax_buckets || {};
    const ac = cfg.asset_classes || {};
    const sem = cfg.semantic || {};
    const coneCfg = cfg.wealth_cone || {};
    const chartCfg = cfg.charts || {};
    const barAlpha = Number(chartCfg.bar_alpha ?? 0.82);
    const compactBp = Number(chartCfg.compact_breakpoint_px || 520);
    const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < compactBp;
    const tickSize = isCompact
      ? Number(chartCfg.font_size_compact || 10)
      : Number(chartCfg.font_size_desktop || 11);
    const legendSize = isCompact
      ? Number(chartCfg.legend_font_size_compact || 9.5)
      : Number(chartCfg.legend_font_size_desktop || 11);

    const xLabels = buckets.map((b) => String(b.period_label || b.period_key || ""));
    const traces = [];
    let barMode = "stack";

    if (CASHFLOW_BARS_MODE === "income_vs_spend") {
      barMode = "group";
      traces.push(
        {
          type: "bar",
          name: "Inflows",
          x: xLabels,
          y: buckets.map((b) => Number(b.total_inflows || 0)),
          marker: { color: WC.rgba(cf.earned_salary, barAlpha) },
          customdata: buckets.map((b) => ({
            start_date: b.start_date,
            end_date: b.end_date,
            drill_cat: "bucket:income",
          })),
          hovertemplate: "Inflows [%{customdata.start_date} .. %{customdata.end_date}]: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "bar",
          name: "Spending, Taxes & Loans",
          x: xLabels,
          y: buckets.map((b) => Number(b.total_spending || 0)),
          marker: { color: WC.rgba(cf.essential, barAlpha) },
          customdata: buckets.map((b) => ({
            start_date: b.start_date,
            end_date: b.end_date,
            drill_cat: "all",
          })),
          hovertemplate: "Outflows [%{customdata.start_date} .. %{customdata.end_date}]: $%{y:,.0f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines+markers",
          name: "Net Cash Flow",
          x: xLabels,
          y: buckets.map((b) => Number(b.net_cash_flow || 0)),
          line: { color: cf.net_savings, width: 2.2 },
          marker: { size: 5, color: cf.net_savings },
          customdata: buckets.map((b) => ({
            start_date: b.start_date,
            end_date: b.end_date,
          })),
          hovertemplate: "Net Cash Flow [%{customdata.start_date} .. %{customdata.end_date}]: $%{y:,.0f}<extra></extra>",
        }
      );
    } else {
      const catMeta = Array.isArray(ts.category_meta) ? ts.category_meta : [];
      const metaByKey = new Map(
        catMeta.map((m) => [String(m.category_key || ""), m])
      );
      const totalsByCat = new Map();
      buckets.forEach((b) => {
        const byCat = b.spending_by_category || {};
        Object.entries(byCat).forEach(([k, val]) => {
          const v = Number(val || 0);
          if (v > 0.005) {
            totalsByCat.set(k, (totalsByCat.get(k) || 0) + v);
          }
        });
      });
      const rankedCats = Array.from(totalsByCat.entries()).sort((a, b) => b[1] - a[1]);
      const topCats = rankedCats.slice(0, 6).map(([k]) => k);
      const restCats = rankedCats.slice(6).map(([k]) => k);
      const palette = [
        cf.essential,
        cf.discretionary,
        tb.traditional,
        tb.roth_hsa,
        ac.bond,
        cf.big_item_set_aside,
      ];

      topCats.forEach((catKey, idx) => {
        const meta = metaByKey.get(catKey) || {};
        const lbl = String(meta.label || catKey);
        const colorHex = palette[idx % palette.length] || cf.essential;
        traces.push({
          type: "bar",
          name: escapePlotlyText(lbl),
          x: xLabels,
          y: buckets.map((b) => Number((b.spending_by_category || {})[catKey] || 0)),
          marker: { color: WC.rgba(colorHex, barAlpha) },
          customdata: buckets.map((b) => ({
            start_date: b.start_date,
            end_date: b.end_date,
            drill_cat: catKey,
          })),
          hovertemplate: `${escapePlotlyText(lbl)} [%{customdata.start_date} .. %{customdata.end_date}]: $%{y:,.0f}<extra></extra>`,
        });
      });

      if (restCats.length > 0) {
        traces.push({
          type: "bar",
          name: `Other (${restCats.length})`,
          x: xLabels,
          y: buckets.map((b) =>
            restCats.reduce(
              (acc, k) => acc + Number((b.spending_by_category || {})[k] || 0),
              0
            )
          ),
          marker: { color: WC.rgba(cf.other_grouped, barAlpha) },
          customdata: buckets.map((b) => ({
            start_date: b.start_date,
            end_date: b.end_date,
            drill_cat: "all",
          })),
          hovertemplate: "Other categories [%{customdata.start_date} .. %{customdata.end_date}]: $%{y:,.0f}<extra></extra>",
        });
      }

      if (buckets.some((b) => Number(b.taxes_paid || 0) > 0.005)) {
        traces.push({
          type: "bar",
          name: "Taxes",
          x: xLabels,
          y: buckets.map((b) => Number(b.taxes_paid || 0)),
          marker: { color: WC.rgba(cf.taxes_paid, barAlpha) },
          customdata: buckets.map((b) => ({
            start_date: b.start_date,
            end_date: b.end_date,
            drill_cat: "taxes",
          })),
          hovertemplate: "Taxes [%{customdata.start_date} .. %{customdata.end_date}]: $%{y:,.0f}<extra></extra>",
        });
      }

      if (buckets.some((b) => Number(b.loan_payments || 0) > 0.005)) {
        traces.push({
          type: "bar",
          name: "Loan Payments",
          x: xLabels,
          y: buckets.map((b) => Number(b.loan_payments || 0)),
          marker: { color: WC.rgba(tb.liabilities, barAlpha) },
          customdata: buckets.map((b) => ({
            start_date: b.start_date,
            end_date: b.end_date,
            drill_cat: "bucket:transfers",
          })),
          hovertemplate: "Loan Payments [%{customdata.start_date} .. %{customdata.end_date}]: $%{y:,.0f}<extra></extra>",
        });
      }
    }

    const layout = {
      barmode: barMode,
      margin: isCompact ? { l: 50, r: 10, t: 54, b: 48 } : { l: 62, r: 16, t: 44, b: 44 },
      height: isCompact ? 305 : 335,
      paper_bgcolor: coneCfg.paper_bgcolor,
      plot_bgcolor: coneCfg.plot_bgcolor,
      hovermode: "x unified",
      font: {
        family: chartCfg.font_family,
        size: tickSize,
        color: sem.text_main,
      },
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: legendSize },
      },
      xaxis: {
        type: "category",
        gridcolor: coneCfg.grid_subtle || coneCfg.grid_color,
        tickfont: { size: tickSize, color: coneCfg.axis_text_color },
      },
      yaxis: {
        type: "linear",
        tickprefix: "$",
        separatethousands: true,
        gridcolor: coneCfg.grid_color,
        zeroline: true,
        zerolinecolor: coneCfg.zero_line_color,
        tickfont: { size: tickSize, color: coneCfg.axis_text_color },
      },
    };

    if (!hostEl._fullLayout) {
      hostEl.innerHTML = "";
    }
    window.Plotly.react(hostEl, traces, WC.charts.withBrandStamp(layout, { categoryAxis: true }), {
      responsive: true,
      displayModeBar: false,
    });

    if (typeof hostEl.removeAllListeners === "function") {
      hostEl.removeAllListeners("plotly_click");
      hostEl.__barsClickBound = false;
    }
    if (typeof hostEl.on === "function" && !hostEl.__barsClickBound) {
      hostEl.__barsClickBound = true;
      hostEl.on("plotly_click", (evt) => {
        const pt = evt && evt.points && evt.points[0];
        const cd = pt && pt.customdata;
        if (cd && cd.start_date && cd.end_date) {
          drillToRegisterFilter(`period:${cd.start_date}|${cd.end_date}|${cd.drill_cat || "all"}`);
        }
      });
    }
  }

  function formatNetWorthRangeSummary(summary) {
    if (!summary || !summary.start_date || !summary.end_date) {
      return "";
    }
    const chgDollars = Number(summary.change_dollars || 0);
    const pctPart =
      summary.change_pct !== null && summary.change_pct !== undefined
        ? ` (${Number(summary.change_pct) >= 0 ? "+" : ""}${fmtPct(summary.change_pct, 1)})`
        : "";
    return `${summary.start_date} → ${summary.end_date} · Start ${fmtCurrency(
      summary.start_net_worth
    )} → Current ${fmtCurrency(summary.end_net_worth)} · Change ${fmtSignedCurrency(
      chgDollars
    )}${pctPart}`;
  }

  function resolveNetWorthProvenanceData(state, rangeKey) {
    const hist = state?.widgets?.net_worth_buckets?.history || {};
    const summaries = hist.range_summaries || {};
    const activeSummary = summaries[rangeKey] || summaries.max || {};
    const fallbackTickers = Array.isArray(activeSummary.fallback_priced_tickers)
      ? activeSummary.fallback_priced_tickers
      : [];
    const downloadableTickers = Array.isArray(activeSummary.downloadable_fallback_tickers)
      ? activeSummary.downloadable_fallback_tickers
      : [];
    const unavailableTickers = Array.isArray(activeSummary.unavailable_fallback_tickers)
      ? activeSummary.unavailable_fallback_tickers
      : [];
    return {
      fallbackTickers,
      downloadableTickers,
      unavailableTickers,
    };
  }

  function formatProvenanceSummaryText(count) {
    const n = Number(count || 0);
    return `Uses register trade prices for ${n} ${
      n === 1 ? "symbol" : "symbols"
    } on dates without market history`;
  }

  function buildNetWorthProvenanceBodyHtml(prov) {
    const downloadable = prov.downloadableTickers || [];
    const unavailable = prov.unavailableTickers || [];
    const sections = [];

    if (downloadable.length > 0) {
      sections.push(`
        <div class="provenance-group">
          <div class="provenance-group-title">Historical symbols available to check on Yahoo Finance (${downloadable.length})</div>
          <p class="provenance-ticker-list">${escapeHtml(downloadable.join(", "))}</p>
          <div class="provenance-action-row">
            <button type="button" class="btn btn-sm" id="btn-backfill-historical-prices">Download historical prices</button>
          </div>
        </div>`);
    }

    if (unavailable.length > 0) {
      sections.push(`
        <div class="provenance-group">
          <div class="provenance-group-title">Delisted, pre-inception, or private symbols using register prices (${unavailable.length})</div>
          <p class="provenance-ticker-list">${escapeHtml(unavailable.join(", "))}</p>
          <p class="field-hint">Yahoo Finance has no market bars for these symbols on those dates, so Ebenezer Money uses your register's recorded trade and archive prices.</p>
        </div>`);
    }

    return sections.join("");
  }

  function renderNetWorthHistoryCard(state) {
    const nwWidget = state?.widgets?.net_worth_buckets || {};
    const hist = nwWidget.history || {};
    const dates = Array.isArray(hist.dates) ? hist.dates : [];
    const summaries = hist.range_summaries || {};
    const activeSummary = summaries[NW_HISTORY_RANGE] || summaries.max || null;
    const summaryText = formatNetWorthRangeSummary(activeSummary);
    const prov = resolveNetWorthProvenanceData(state, NW_HISTORY_RANGE);
    const provHiddenAttr = prov.fallbackTickers.length === 0 ? " hidden" : "";

    const modePill = (key, label) => {
      const active = NW_HISTORY_MODE === key;
      return `<button type="button" class="pill-btn ${
        active ? "is-active" : ""
      }" data-nw-history-mode="${key}" aria-pressed="${active ? "true" : "false"}">${label}</button>`;
    };
    const rangePill = (key, label) => {
      const active = NW_HISTORY_RANGE === key;
      return `<button type="button" class="pill-btn ${
        active ? "is-active" : ""
      }" data-nw-history-range="${key}" aria-pressed="${active ? "true" : "false"}">${label}</button>`;
    };
    const scalePill = (key, label) => {
      const active = NW_HISTORY_SCALE === key;
      return `<button type="button" class="pill-btn ${
        active ? "is-active" : ""
      }" data-nw-history-scale="${key}" aria-pressed="${active ? "true" : "false"}">${label}</button>`;
    };

    const bodyHtml =
      dates.length === 0
        ? `
          <p class="field-hint" id="networth-history-empty-note" style="margin:0.25rem 0;">
            Add an account and enter or import register history on Accounts to track household net worth over time.
          </p>`
        : `
          <div class="networth-history-toolbar">
            <span class="sample-basis-badge" id="networth-history-period-summary">${escapeHtml(
              summaryText
            )}</span>
            <div class="networth-history-controls">
              <div class="pill-group" role="group" aria-label="Net worth view mode">
                ${modePill("totals", "Totals")}
                ${modePill("buckets", "By Tax Bucket")}
              </div>
              <div class="pill-group" role="group" aria-label="Net worth date range">
                ${rangePill("1y", "1Y")}
                ${rangePill("3y", "3Y")}
                ${rangePill("5y", "5Y")}
                ${rangePill("10y", "10Y")}
                ${rangePill("max", "Max")}
              </div>
              <div class="pill-group" role="group" aria-label="Net worth vertical scale">
                ${scalePill("log", "Log")}
                ${scalePill("linear", "Linear")}
              </div>
            </div>
          </div>
          <p id="networth-history-scale-note" class="field-hint" style="margin:0 0 0.4rem;" hidden></p>
          <div id="networth-history-chart" class="plotly-chart-host networth-history-chart-host" role="img" aria-label="Historical household net worth chart"></div>
          <details class="eb-accordion networth-provenance-accordion" id="networth-history-provenance-note"${provHiddenAttr}>
            <summary id="networth-history-provenance-summary">${escapeHtml(
              formatProvenanceSummaryText(prov.fallbackTickers.length)
            )}</summary>
            <div class="eb-accordion-body" id="networth-history-provenance-body">${buildNetWorthProvenanceBodyHtml(
              prov
            )}</div>
          </details>`;

    return `
      <article class="widget-card is-wide" id="overview-networth-history-card" data-widget-id="net_worth_history">
        <header>
          <div>
            <h2>Net Worth Over Time</h2>
            <p class="field-hint">Reconstructed from your account registers and end-of-day share prices, including closed rollover accounts during the dates they were open.</p>
          </div>
        </header>
        <div>${bodyHtml}</div>
      </article>`;
  }

  function updateNetWorthHistoryToolbarDom() {
    const card = document.getElementById("overview-networth-history-card");
    if (!card) return;
    card.querySelectorAll("[data-nw-history-mode]").forEach((btn) => {
      const act = btn.getAttribute("data-nw-history-mode") === NW_HISTORY_MODE;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", act ? "true" : "false");
    });
    card.querySelectorAll("[data-nw-history-range]").forEach((btn) => {
      const act = btn.getAttribute("data-nw-history-range") === NW_HISTORY_RANGE;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", act ? "true" : "false");
    });
    card.querySelectorAll("[data-nw-history-scale]").forEach((btn) => {
      const act = btn.getAttribute("data-nw-history-scale") === NW_HISTORY_SCALE;
      btn.classList.toggle("is-active", act);
      btn.setAttribute("aria-pressed", act ? "true" : "false");
    });
    const hist = WC.state.payload?.widgets?.net_worth_buckets?.history || {};
    const summaries = hist.range_summaries || {};
    const activeSummary = summaries[NW_HISTORY_RANGE] || summaries.max || null;
    const sumEl = document.getElementById("networth-history-period-summary");
    if (sumEl) {
      sumEl.textContent = formatNetWorthRangeSummary(activeSummary);
    }

    const prov = resolveNetWorthProvenanceData(WC.state.payload, NW_HISTORY_RANGE);
    const provDetailsEl = document.getElementById("networth-history-provenance-note");
    if (provDetailsEl) {
      const shouldHide = prov.fallbackTickers.length === 0;
      provDetailsEl.hidden = shouldHide;
      if (shouldHide) {
        provDetailsEl.open = false;
      }
      const provSumEl = document.getElementById("networth-history-provenance-summary");
      if (provSumEl) {
        provSumEl.textContent = formatProvenanceSummaryText(prov.fallbackTickers.length);
      }
      const provBodyEl = document.getElementById("networth-history-provenance-body");
      if (provBodyEl) {
        provBodyEl.innerHTML = buildNetWorthProvenanceBodyHtml(prov);
      }
    }
  }

  function mountNetWorthHistoryChart() {
    const hostEl = document.getElementById("networth-history-chart");
    if (!hostEl || !window.Plotly) return;
    const hist = WC.state.payload?.widgets?.net_worth_buckets?.history || {};
    const allDates = Array.isArray(hist.dates) ? hist.dates : [];
    if (allDates.length === 0) return;

    const summaries = hist.range_summaries || {};
    const activeSummary = summaries[NW_HISTORY_RANGE] || summaries.max || { start_index: 0 };
    const startIdx = Math.max(
      0,
      Math.min(allDates.length - 1, Number(activeSummary.start_index || 0))
    );

    const sliceArr = (arr) => (Array.isArray(arr) ? arr.slice(startIdx) : []);
    const xDates = allDates.slice(startIdx);
    const totalSeries = sliceArr(hist.total_net_worth);
    const liquidSeries = sliceArr(hist.liquid_net_worth);
    const tradSeries = sliceArr(hist.trad_bal);
    const hsaSeries = sliceArr(hist.hsa_bal);
    const rothOnlySeries = sliceArr(hist.roth_only_bal);
    const taxableSeries = sliceArr(hist.taxable_bal);
    const cashSeries = sliceArr(hist.cash_bal);
    const otherSeries = sliceArr(hist.other_asset_bal);
    const liabSeries = sliceArr(hist.liability_bal);
    const hasLiab = Boolean(hist.has_liabilities) && liabSeries.some((v) => Number(v || 0) > 0.005);

    const cfg = WC.viz();
    const sem = cfg.semantic || {};
    const tb = cfg.tax_buckets || {};
    const coneCfg = cfg.wealth_cone || {};
    const chartCfg = cfg.charts || {};
    const compactBreakpoint = Number(chartCfg.compact_breakpoint_px || 520);
    const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < compactBreakpoint;
    const areaAlpha = Number(chartCfg.area_fill_alpha || 0.46);
    const primaryW = Number(chartCfg.primary_line_width || 2.8);
    const secondaryW = Number(chartCfg.secondary_line_width || 1.8);

    const hasNonPositiveTotal =
      Boolean(activeSummary.has_nonpositive_total) ||
      totalSeries.some((v) => Number(v || 0) <= 0);
    let effectiveScale = NW_HISTORY_SCALE;
    let fellBackToLinear = false;
    if (NW_HISTORY_SCALE === "log") {
      if (NW_HISTORY_MODE === "totals") {
        const hasNonPosLiquid = liquidSeries.some((v) => Number(v || 0) <= 0);
        if (hasNonPositiveTotal || hasNonPosLiquid) {
          effectiveScale = "linear";
          fellBackToLinear = true;
        }
      } else if (hasNonPositiveTotal) {
        effectiveScale = "linear";
        fellBackToLinear = true;
      }
    }

    const scaleNoteEl = document.getElementById("networth-history-scale-note");
    if (scaleNoteEl) {
      if (fellBackToLinear) {
        scaleNoteEl.textContent =
          "Displayed on a linear scale because this window includes zero or negative balances.";
        scaleNoteEl.hidden = false;
      } else {
        scaleNoteEl.textContent = "";
        scaleNoteEl.hidden = true;
      }
    }

    const traces = [];
    const positiveYValues = [];

    if (NW_HISTORY_MODE === "totals") {
      totalSeries.forEach((v) => {
        if (Number(v) > 0) positiveYValues.push(Number(v));
      });
      liquidSeries.forEach((v) => {
        if (Number(v) > 0) positiveYValues.push(Number(v));
      });

      traces.push({
        type: "scatter",
        mode: xDates.length <= 2 ? "lines+markers" : "lines",
        name: "Total Net Worth",
        x: xDates,
        y: totalSeries,
        line: { color: coneCfg.p50_median, width: primaryW },
        fill: effectiveScale === "linear" ? "tozeroy" : "none",
        fillcolor: WC.rgba(coneCfg.p50_median, 0.1),
        hovertemplate: "<b>Total Net Worth</b>: %{y:$,.0f}<extra>%{x}</extra>",
      });
      traces.push({
        type: "scatter",
        mode: xDates.length <= 2 ? "lines+markers" : "lines",
        name: "Liquid Portfolio",
        x: xDates,
        y: liquidSeries,
        line: { color: coneCfg.optimal_plan, width: secondaryW, dash: "dot" },
        hovertemplate: "<b>Liquid Portfolio</b>: %{y:$,.0f}<extra>%{x}</extra>",
      });
      if (hasLiab) {
        liabSeries.forEach((v) => {
          if (Number(v) > 0) positiveYValues.push(Number(v));
        });
        traces.push({
          type: "scatter",
          mode: xDates.length <= 2 ? "lines+markers" : "lines",
          name: "Liabilities (Debt)",
          x: xDates,
          y: liabSeries.map((v) => (effectiveScale === "log" && Number(v) <= 0 ? null : Number(v))),
          line: { color: tb.liabilities, width: secondaryW, dash: "dash" },
          hovertemplate: "<b>Liabilities</b>: %{y:$,.0f}<extra>%{x}</extra>",
        });
      }
    } else {
      const bucketDefs = [
        { key: "trad", name: "Traditional", values: tradSeries, color: tb.traditional },
        { key: "roth", name: "Roth", values: rothOnlySeries, color: tb.roth_hsa },
        { key: "hsa", name: "HSA", values: hsaSeries, color: tb.hsa },
        { key: "taxable", name: "Taxable", values: taxableSeries, color: tb.taxable },
        { key: "cash", name: "Cash", values: cashSeries, color: tb.cash },
        { key: "other", name: "Home & Other", values: otherSeries, color: tb.home_other },
      ];
      bucketDefs.forEach((b) => {
        const hasAny = b.values.some((v) => Number(v || 0) > 0.005);
        if (!hasAny) return;
        b.values.forEach((v) => {
          if (Number(v) > 0) positiveYValues.push(Number(v));
        });
        if (effectiveScale === "linear") {
          traces.push({
            type: "scatter",
            mode: "lines",
            name: b.name,
            x: xDates,
            y: b.values.map((v) => Math.max(0, Number(v || 0))),
            stackgroup: "assets",
            line: { color: b.color, width: 1.5 },
            fillcolor: WC.rgba(b.color, areaAlpha),
            hovertemplate: `<b>${b.name}</b>: %{y:$,.0f}<extra>%{x}</extra>`,
          });
        } else {
          traces.push({
            type: "scatter",
            mode: xDates.length <= 2 ? "lines+markers" : "lines",
            name: b.name,
            x: xDates,
            y: b.values.map((v) => (Number(v) > 0 ? Number(v) : null)),
            line: { color: b.color, width: secondaryW },
            connectgaps: false,
            hovertemplate: `<b>${b.name}</b>: %{y:$,.0f}<extra>%{x}</extra>`,
          });
        }
      });

      if (effectiveScale === "linear") {
        totalSeries.forEach((v) => {
          if (Number(v) > 0) positiveYValues.push(Number(v));
        });
        traces.push({
          type: "scatter",
          mode: "lines",
          name: "Total Net Worth",
          x: xDates,
          y: totalSeries,
          line: { color: sem.text_main, width: primaryW },
          hovertemplate: "<b>Total Net Worth</b>: %{y:$,.0f}<extra>%{x}</extra>",
        });
      }

      if (hasLiab) {
        liabSeries.forEach((v) => {
          if (Number(v) > 0) positiveYValues.push(Number(v));
        });
        traces.push({
          type: "scatter",
          mode: xDates.length <= 2 ? "lines+markers" : "lines",
          name: "Liabilities (Debt)",
          x: xDates,
          y:
            effectiveScale === "linear"
              ? liabSeries.map((v) => -Math.abs(Number(v || 0)))
              : liabSeries.map((v) => (Number(v) > 0 ? Number(v) : null)),
          line: { color: tb.liabilities, width: secondaryW, dash: "dash" },
          hovertemplate: "<b>Liabilities</b>: %{y:$,.0f}<extra>%{x}</extra>",
        });
      }

      if (effectiveScale === "log" && positiveYValues.length === 0) {
        effectiveScale = "linear";
      }
    }

    let yAxis;
    if (effectiveScale === "log" && positiveYValues.length > 0) {
      const minPos = Math.min(...positiveYValues);
      const maxPos = Math.max(...positiveYValues);
      yAxis = {
        ...WC.charts.buildCleanLogCurrencyAxis(minPos, maxPos),
        tickfont: { color: coneCfg.axis_text_color },
      };
    } else {
      yAxis = {
        type: "linear",
        tickprefix: "$",
        separatethousands: true,
        gridcolor: coneCfg.grid_color,
        zeroline: true,
        zerolinecolor: coneCfg.zero_line_color,
        tickfont: { color: coneCfg.axis_text_color },
      };
    }

    const layout = {
      margin: isCompact ? { l: 54, r: 12, t: 10, b: 44 } : { l: 64, r: 18, t: 12, b: 42 },
      height: isCompact ? 290 : 320,
      paper_bgcolor: coneCfg.paper_bgcolor,
      plot_bgcolor: coneCfg.plot_bgcolor,
      hovermode: "x unified",
      font: {
        family: chartCfg.font_family,
        size: isCompact
          ? Number(chartCfg.font_size_compact || 10)
          : Number(chartCfg.font_size_desktop || 11),
        color: sem.text_main,
      },
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: {
          size: isCompact
            ? Number(chartCfg.legend_font_size_compact || 9.5)
            : Number(chartCfg.legend_font_size_desktop || 11),
        },
      },
      xaxis: {
        type: "date",
        gridcolor: coneCfg.grid_subtle || coneCfg.grid_color,
        tickfont: { color: coneCfg.axis_text_color },
      },
      yaxis: yAxis,
    };

    if (!hostEl._fullLayout) {
      hostEl.innerHTML = "";
    }
    window.Plotly.react(hostEl, traces, WC.charts.withBrandStamp(layout), {
      responsive: true,
      displayModeBar: false,
    });
  }

  function init() {
    const grid = document.getElementById("dashboard-grid");
    if (!grid || grid.__wcOverviewBound) return;
    grid.__wcOverviewBound = true;

    grid.addEventListener(
      "click",
      WC.ui.runUiAsync(async (e) => {
      if (WC.state.activeTab !== "overview") return;

      const nwModeBtn = e.target.closest("[data-nw-history-mode]");
      if (nwModeBtn) {
        NW_HISTORY_MODE = nwModeBtn.getAttribute("data-nw-history-mode") || "totals";
        updateNetWorthHistoryToolbarDom();
        mountNetWorthHistoryChart();
        return;
      }

      const nwRangeBtn = e.target.closest("[data-nw-history-range]");
      if (nwRangeBtn) {
        NW_HISTORY_RANGE = nwRangeBtn.getAttribute("data-nw-history-range") || "max";
        updateNetWorthHistoryToolbarDom();
        mountNetWorthHistoryChart();
        return;
      }

      const nwScaleBtn = e.target.closest("[data-nw-history-scale]");
      if (nwScaleBtn) {
        NW_HISTORY_SCALE = nwScaleBtn.getAttribute("data-nw-history-scale") || "log";
        updateNetWorthHistoryToolbarDom();
        mountNetWorthHistoryChart();
        return;
      }

      const backfillBtn = e.target.closest("#btn-backfill-historical-prices");
      if (backfillBtn) {
        if (backfillBtn.disabled || WC.state.busyDepth > 0) return;
        return withGlobalBusy(
          "Downloading one-time historical prices from Yahoo Finance…",
          async () => {
            const res = await WC.api.request("/api/market-data/backfill-historical", {
              method: "POST",
            });
            await WC.api.refreshDashboard();
            const dlCount = Array.isArray(res?.backfilled_tickers)
              ? res.backfilled_tickers.length
              : 0;
            const unavailCount = Array.isArray(res?.unavailable_tickers)
              ? res.unavailable_tickers.length
              : 0;
            const remCount = Array.isArray(res?.remaining_tickers)
              ? res.remaining_tickers.length
              : 0;
            const parts = [
              `Downloaded history for ${dlCount} ${dlCount === 1 ? "symbol" : "symbols"}`,
            ];
            if (unavailCount > 0) {
              parts.push(
                `${unavailCount} delisted/unavailable ${
                  unavailCount === 1 ? "symbol" : "symbols"
                } kept register prices`
              );
            }
            if (res?.rate_limited) {
              parts.push(
                `Paused due to Yahoo rate limit — ${remCount} ${
                  remCount === 1 ? "symbol" : "symbols"
                } remaining`
              );
            } else if (res?.network_unreachable) {
              parts.push(
                `Network connection unavailable — ${remCount} ${
                  remCount === 1 ? "symbol" : "symbols"
                } remaining`
              );
            }
            showNotice(
              `${parts.join("; ")}.`,
              Boolean(res?.rate_limited || res?.network_unreachable)
            );
          }
        ).catch((err) => {
          showNotice(
            err?.userMessage || err?.message || "Could not download historical prices.",
            true
          );
        });
      }

      const drillBtn = e.target.closest("[data-drill-cashflow]");
      if (drillBtn) {
        const pfx = String(drillBtn.getAttribute("data-drill-period") || "");
        drillToRegisterFilter(pfx + String(drillBtn.getAttribute("data-drill-cashflow") || ""));
        return;
      }

      const drillPayeeBtn = e.target.closest("[data-drill-payee]");
      if (drillPayeeBtn) {
        const payee = String(drillPayeeBtn.getAttribute("data-drill-payee") || "").trim();
        if (payee) {
          const { start: pStart, end: pEnd } = overviewSankeyDateBounds();
          if (pStart || pEnd) {
            drillToRegisterFilter(`search_period:${pStart}|${pEnd}|${payee}`);
          } else {
            drillToRegisterFilter(`search:${payee}`);
          }
        }
        return;
      }

      const cfViewBtn = e.target.closest("[data-cashflow-view]");
      if (cfViewBtn) {
        CASHFLOW_ACTIVE_VIEW = cfViewBtn.getAttribute("data-cashflow-view") || "sankey";
        updateCashFlowViewToolbarDom();
        if (CASHFLOW_ACTIVE_VIEW === "bars") {
          mountCashFlowBarsChart();
        } else {
          mountCashFlowSankeyChart();
        }
        return;
      }

      const cfGranBtn = e.target.closest("[data-cashflow-granularity]");
      if (cfGranBtn) {
        CASHFLOW_BARS_GRANULARITY =
          cfGranBtn.getAttribute("data-cashflow-granularity") || "monthly";
        updateCashFlowViewToolbarDom();
        mountCashFlowBarsChart();
        return;
      }

      const cfModeBtn = e.target.closest("[data-cashflow-bars-mode]");
      if (cfModeBtn) {
        CASHFLOW_BARS_MODE = cfModeBtn.getAttribute("data-cashflow-bars-mode") || "spending";
        updateCashFlowViewToolbarDom();
        mountCashFlowBarsChart();
        return;
      }

      const gotoUpcomingBtn = e.target.closest("#btn-overview-goto-upcoming-accounts");
      if (gotoUpcomingBtn) {
        WC.ui.closeOpenPopovers?.();
        const navRes = await WC.selectAppTab("accounts");
        if (navRes === false || WC.getActiveTab() !== "accounts") return;
        const acctTab = WC.getTab("accounts");
        if (acctTab && typeof acctTab.resetFilters === "function") {
          acctTab.resetFilters();
          WC.renderDashboardGrid();
          await acctTab.fetchRegister?.();
        }
        return;
      }

      const catLevelBtn = e.target.closest("[data-sankey-cat-level]");
      if (catLevelBtn) {
        const nextLevel = catLevelBtn.getAttribute("data-sankey-cat-level");
        SANKEY_CATEGORY_LEVEL = nextLevel === "sub" ? "sub" : "top";
        document.querySelectorAll("[data-sankey-cat-level]").forEach((btn) => {
          const active = btn.getAttribute("data-sankey-cat-level") === SANKEY_CATEGORY_LEVEL;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
        mountCashFlowSankeyChart();
        return;
      }

      const presetBtn = e.target.closest("[data-sankey-preset]");
      if (presetBtn) {
        const preset = presetBtn.getAttribute("data-sankey-preset") || "12m";
        const { start, end } = resolvePresetWindowDates(preset, WC.state.payload);
        SANKEY_ACTIVE_PRESET = preset;
        SANKEY_START_DATE = start;
        SANKEY_END_DATE = end;
        const startEl = document.getElementById("sankey-start-date");
        const endEl = document.getElementById("sankey-end-date");
        if (startEl) startEl.value = start;
        if (endEl) endEl.value = end;

        const periodKey =
          preset === "ytd" ? "ytd" : preset === "prior_yr" ? "last_calendar_year" : "last_12m";
        const cached =
          WC.state.payload?.widgets?.cash_flow_run_rate?.sankey_by_period?.[periodKey] || null;
        if (cached && cached.start_date === start && cached.end_date === end) {
          SANKEY_FETCH_SEQ += 1;
          OVERVIEW_SANKEY_DATA = cached;
          updateSankeyHeaderSummaryDom();
          const tpTbody = document.getElementById("overview-top-payees-tbody");
          if (tpTbody && WC.state.payload) {
            tpTbody.innerHTML = buildTopPayeesRowsHtml(WC.state.payload);
          }
          mountCashFlowSankeyChart();
          return;
        }

        updateSankeyHeaderSummaryDom();
        fetchSankeyForWindow(start, end).catch((err) => {
          showNotice(`Could not load cash-flow window: ${err.message}`, true);
        });
      }
    })
    );

    grid.addEventListener("change", (e) => {
      if (WC.state.activeTab !== "overview" || !e.target) return;

      if (e.target.id === "sankey-start-date" || e.target.id === "sankey-end-date") {
        const s = document.getElementById("sankey-start-date")?.value || SANKEY_START_DATE;
        const en = document.getElementById("sankey-end-date")?.value || SANKEY_END_DATE;
        SANKEY_ACTIVE_PRESET = "custom";
        SANKEY_START_DATE = s;
        SANKEY_END_DATE = en;
        updateSankeyHeaderSummaryDom();
        fetchSankeyForWindow(s, en).catch((err) => {
          showNotice(`Could not load cash-flow window: ${err.message}`, true);
        });
        return;
      }

      if (e.target.id === "sankey-topn-input") {
        const [minTopN, maxTopN] = WC.bounds.range("sankey_top_n");
        const rawN = Math.round(Number(e.target.value || 10));
        SANKEY_TOPN = Number.isFinite(rawN)
          ? Math.min(maxTopN, Math.max(minTopN, rawN))
          : 10;
        e.target.value = String(SANKEY_TOPN);
        mountCashFlowSankeyChart();
      }
    });

    const dismissCalloutBtn = document.getElementById("btn-dismiss-community-callout");
    if (dismissCalloutBtn && dismissCalloutBtn.getAttribute("data-bound-dismiss") !== "1") {
      dismissCalloutBtn.setAttribute("data-bound-dismiss", "1");
      dismissCalloutBtn.addEventListener("click", () => dismissCommunityCallout());
    }

    grid.addEventListener("input", (e) => {
      if (WC.state.activeTab !== "overview" || !e.target) return;
      if (e.target.id === "sankey-topn-input") {
        const rawStr = String(e.target.value || "").trim();
        if (rawStr === "") return;
        const [minTopN, maxTopN] = WC.bounds.range("sankey_top_n");
        const rawN = Math.round(Number(rawStr));
        if (Number.isFinite(rawN) && rawN >= minTopN && rawN <= maxTopN) {
          SANKEY_TOPN = rawN;
          mountCashFlowSankeyChart();
        }
      }
    });
  }

  function renderGrid(gridEl, state) {
    if (!OVERVIEW_SANKEY_DATA) {
      syncInitialSankeyState(state);
    }
    syncCommunityCallout(state);
    gridEl.innerHTML =
      renderNetWorthBucketsCard(state) +
      renderCashFlowRunRateCard(state) +
      renderNetWorthHistoryCard(state) +
      renderCashFlowSankeyCard(state);
    initPopovers(gridEl);
  }

  function mountCharts() {
    mountNetWorthHistoryChart();
    if (CASHFLOW_ACTIVE_VIEW === "bars") {
      mountCashFlowBarsChart();
    } else {
      mountCashFlowSankeyChart();
    }
  }

  function onStateUpdated({ resetDirtyForms, payload }) {
    if (resetDirtyForms || SANKEY_ACTIVE_PRESET === "12m" || !OVERVIEW_SANKEY_DATA) {
      syncInitialSankeyState(payload);
    } else if (SANKEY_ACTIVE_PRESET === "ytd" || SANKEY_ACTIVE_PRESET === "prior_yr") {
      const periodKey = SANKEY_ACTIVE_PRESET === "ytd" ? "ytd" : "last_calendar_year";
      const cached = payload?.widgets?.cash_flow_run_rate?.sankey_by_period?.[periodKey];
      if (cached) {
        OVERVIEW_SANKEY_DATA = cached;
        SANKEY_START_DATE = cached.start_date || SANKEY_START_DATE;
        SANKEY_END_DATE = cached.end_date || SANKEY_END_DATE;
      }
    } else if (
      SANKEY_ACTIVE_PRESET === "custom" &&
      SANKEY_START_DATE &&
      SANKEY_END_DATE &&
      SANKEY_START_DATE <= SANKEY_END_DATE
    ) {
      return fetchSankeyForWindow(SANKEY_START_DATE, SANKEY_END_DATE).catch(() => {});
    }
  }

  WC.overview = Object.assign(WC.overview || {}, {
    onStateUpdated,
    syncCommunityCallout,
    dismissCommunityCallout,
  });

  WC.registerTab("overview", {
    init,
    renderGrid,
    mountCharts,
    onStateUpdated,
  });
})();
