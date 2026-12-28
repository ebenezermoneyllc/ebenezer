/**
 * Ebenezer Money Portfolios Charts, Drift & Trade History (`portfolios/port_charts_and_trades.js`)
 *
 * Renders Strategy Backtest (3-panel synchronized Plotly chart, Python zoom window
 * `/api/portfolio/backtest`, and 6-metric comparison table), My Actual Returns (TWR & XIRR
 * Plotly chart + cash-flow-matched benchmark table), Target Strategy vs. Today's Signal vs.
 * Actual Holdings (`Summary | By Tax Bucket`), and lazy-loaded Strategy Positions, Exit
 * Triggers & Trade History (`/api/portfolio/trades`).
 *
 * Zero raw hex or hardcoded rgba literals; zero financial math in JavaScript.
 */

(function () {
  "use strict";

  const WC = window.WC;
  const P = WC?.portfolios;
  if (!WC || !P) {
    throw new Error("port_state_and_helpers.js must load before port_charts_and_trades.js");
  }

  const S = P.state;
  const {
    escapeHtml,
    escapePlotlyText,
    currency: fmtCurrency,
    currencyExact: fmtCurrencyExact,
    signedCurrency: fmtSignedCurrency,
    pct: fmtPct,
  } = WC.fmt;
  const { showNotice, initPopovers } = WC.ui;

  function renderSampleBadgeInnerHtml(badge) {
    const winLbl =
      badge.window_label ||
      (badge.start_date && badge.end_date
        ? `${badge.start_date} to ${badge.end_date}`
        : "Common overlap");
    return `
      <strong>Historical sample window:</strong> [${escapeHtml(winLbl)}] (${Number(
      badge.sample_years || 0
    ).toFixed(1)} yrs) ·
      Target Strategy CAGR: <strong>${fmtPct(badge.historical_cagr_pct, 1)}</strong> ·
      Volatility σ: <strong>${fmtPct(badge.historical_volatility_sigma_pct, 1)}</strong> ·
      Shortest history: <strong>${escapeHtml(badge.limiting_ticker || "—")}</strong>
    `;
  }

  function renderBacktestMetricsRowsHtml(normalizedSeries) {
    return (normalizedSeries || [])
      .map((s) => {
        const m = s.metrics || {};
        const cagrCls = P.cagrTextClass(m.cagr);
        return `
          <tr>
            <th scope="row">
              <div>${escapeHtml(s.name)}</div>
              ${s.window_note ? `<div class="field-hint">${escapeHtml(s.window_note)}</div>` : ""}
            </th>
            <td>${escapeHtml(s.trend_rule)}</td>
            <td class="num-col${cagrCls ? " " + cagrCls : ""}">${fmtPct(m.cagr, 1)}</td>
            <td class="num-col">${fmtPct(m.volatility_sigma, 1)}</td>
            <td class="num-col text-red">${fmtPct(m.max_drawdown, 1)}</td>
            <td class="num-col">${Number(m.sharpe_ratio || 0).toFixed(2)}</td>
            <td class="num-col">${Number(m.sortino_ratio || 0).toFixed(2)}</td>
            <td class="num-col">${fmtPct(m.time_in_market, 1)}</td>
          </tr>`;
      })
      .join("");
  }

  function renderPillButtonsHtml(items, attrName, activeKey, escapeLabel = false) {
    return items
      .map((it) => {
        const isAct = activeKey === it.key;
        const lbl = escapeLabel ? escapeHtml(it.label) : it.label;
        return `<button type="button" class="pill-btn ${isAct ? "is-active" : ""}" ${attrName}="${it.key}" aria-pressed="${isAct}">${lbl}</button>`;
      })
      .join("");
  }

  function renderPerformanceSectionHtml(state, activeData, activeName, requiresInitialSync) {
    const perfViewPillsHtml = renderPillButtonsHtml(
      [
        { key: "backtest", label: "Strategy Backtest" },
        { key: "actual", label: "My Actual Returns" },
      ],
      "data-portfolio-perf-view",
      S.PORTFOLIO_PERF_VIEW
    );
    const scalePillsHtml = renderPillButtonsHtml(
      [
        { key: "log", label: "Log" },
        { key: "linear", label: "Linear" },
      ],
      "data-portfolio-scale",
      S.PORTFOLIO_CHART_SCALE
    );

    let performanceBodyHtml = "";
    if (requiresInitialSync) {
      performanceBodyHtml = P.renderColdBootSyncCardHtml();
    } else if (S.PORTFOLIO_PERF_VIEW === "actual") {
      const arScopeObj = P.getActualReturnsScopeData(state, activeData);
      const activeWin = P.resolveActualReturnsWindow(arScopeObj);
      const scopePillsHtml = renderPillButtonsHtml(
        [
          { key: "portfolio", label: activeName },
          { key: "all", label: "All Investment Accounts" },
        ],
        "data-actual-returns-scope",
        S.ACTUAL_RETURNS_SCOPE,
        true
      );
      const activeActualKey = activeWin?.key || S.ACTUAL_RETURNS_RANGE;
      const actualRangePillsHtml = renderPillButtonsHtml(
        [
          { key: "ytd", label: "YTD" },
          { key: "1y", label: "1Y" },
          { key: "3y", label: "3Y" },
          { key: "5y", label: "5Y" },
          { key: "max", label: "Max" },
        ],
        "data-actual-returns-range",
        activeActualKey
      );

      const hasActualHistory = Boolean(arScopeObj.has_history && activeWin);
      const actualInfoBtnHtml = `<button type="button" class="info-popover-btn" popovertarget="actual-returns-info-popover" aria-label="How TWR, Personal XIRR, and cash-flow-matched benchmarks work">ⓘ</button>`;
      const actualInfoPopoverHtml = `
        ${hasActualHistory ? "" : actualInfoBtnHtml}
        <div id="actual-returns-info-popover" popover="auto" class="eb-popover" aria-label="Personal returns methodology">
          <strong>Time-Weighted Return (TWR) vs. Personal Return (XIRR)</strong>
          <p style="margin:0.35rem 0 0;"><strong>Time-Weighted Return (TWR):</strong> Chains daily sub-period returns removing external deposits and withdrawals, measuring pure investment selection.</p>
          <p style="margin:0.35rem 0 0;"><strong>Personal Return (XIRR):</strong> Solves for the exact dollar-weighted return across your starting value, dated deposits/withdrawals, and ending balance. For example, depositing $50,000 right before a market rally or drop changes Personal Return (XIRR) more than Time-Weighted Return (TWR) because more of your dollars were invested during that move. Windows shorter than 1 year (such as YTD) report unannualized period return rather than extrapolating part-year moves.</p>
          <p style="margin:0.35rem 0 0;"><strong>Cash-Flow-Matched Benchmarks &amp; Rollovers:</strong> Invests your starting balance and every external deposit or withdrawal on the exact same date into S&amp;P 500 (SPY) and Classic 60/40 (60% SPY / 40% AGG). Closed rollover accounts (such as a former 401(k) rolled into an IRA) stay chained across active dates with $0 external cash flow on paired rollovers.</p>
        </div>`;

      let actualContentHtml = "";
      if (!hasActualHistory) {
        actualContentHtml = `
          <div class="actual-returns-empty-state" id="actual-returns-empty-state">
            No dated investment entries or balances recorded in ${escapeHtml(
              arScopeObj.scope_label || activeName
            )} yet. Import statements or record share entries on the Accounts tab to compare your personal TWR and XIRR against cash-flow-matched benchmarks.
          </div>`;
      } else {
        const isAnn =
          activeWin.is_annualized !== undefined
            ? Boolean(activeWin.is_annualized)
            : Number(activeWin.span_days || 0) >= 365;
        const retTag = isAnn ? "Ann." : "Period";
        const basisNote = isAnn ? "Annualized" : "Period return (unannualized)";
        const closedCnt = Number(arScopeObj.included_closed_accounts || 0);
        const closedNote =
          closedCnt > 0
            ? ` · Includes ${closedCnt} closed rollover account${closedCnt === 1 ? "" : "s"}`
            : "";
        const compRowsHtml = (activeWin.comparison || [])
          .map((row) => {
            const dGain = Number(row.dollar_gain || 0);
            const twrVal = Number(row.twr_pct || 0);
            const hasXirr = row.xirr_pct !== null && row.xirr_pct !== undefined;
            const xirrText = hasXirr ? P.formatSignedPctInline(row.xirr_pct, 2) : "—";
            const xirrCls = !hasXirr ? "" : Number(row.xirr_pct) >= 0 ? "text-green" : "text-red";
            return `
              <tr>
                <th scope="row">${escapeHtml(row.name)}</th>
                <td class="num-col">${fmtCurrency(row.starting_value)}</td>
                <td class="num-col">${fmtSignedCurrency(row.net_contributions)}</td>
                <td class="num-col"><strong>${fmtCurrency(row.ending_value)}</strong></td>
                <td class="num-col ${dGain >= 0 ? "text-green" : "text-red"}">${fmtSignedCurrency(dGain)}</td>
                <td class="num-col ${twrVal >= 0 ? "text-green" : "text-red"}">${P.formatSignedPctInline(twrVal, 2)}</td>
                <td class="num-col ${xirrCls}">${escapeHtml(xirrText)}</td>
                <td class="num-col">${fmtPct(row.volatility_pct, 1)}</td>
                <td class="num-col text-red">${fmtPct(row.max_drawdown_pct, 1)}</td>
              </tr>`;
          })
          .join("");

        actualContentHtml = `
          <div class="sample-basis-badge" id="actual-returns-basis-badge">
            <strong>Evaluated register window:</strong> [${escapeHtml(activeWin.start_date)} to ${escapeHtml(activeWin.end_date)}] (${Number(activeWin.span_days || 0)} days · ${basisNote})${escapeHtml(closedNote)}
          </div>
          <div id="portfolio-actual-returns-chart" class="plotly-chart-host" role="img" aria-label="Actual portfolio dollar value compared with net invested capital and cash-flow-matched benchmarks"></div>
          <div tabindex="0" role="region" aria-label="Actual personal returns vs cash-flow-matched benchmarks" class="table-wrapper">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Portfolio / Benchmark</th>
                  <th class="num-col">Starting Value</th>
                  <th class="num-col">Net Contributions</th>
                  <th class="num-col">Ending Value</th>
                  <th class="num-col">Dollar Gain</th>
                  <th class="num-col">TWR (${retTag})</th>
                  <th class="num-col">Personal XIRR (${retTag}) ${actualInfoBtnHtml}</th>
                  <th class="num-col">Volatility σ (Ann.)</th>
                  <th class="num-col">Worst Drop</th>
                </tr>
              </thead>
              <tbody id="actual-returns-metrics-tbody">${compRowsHtml}</tbody>
            </table>
          </div>`;
      }

      performanceBodyHtml = `
        <div class="sub-card-head">
          <h3>My Actual Returns vs. Cash-Flow-Matched Benchmarks</h3>
          <div class="chart-toolbar">
            <div class="pill-group" role="group" aria-label="Performance view mode">${perfViewPillsHtml}</div>
            <div class="pill-group" role="group" aria-label="Actual returns account scope">${scopePillsHtml}</div>
            <div class="pill-group" role="group" aria-label="Actual returns timeframe">${actualRangePillsHtml}</div>
            <div class="pill-group" role="group" aria-label="Y-axis scale">${scalePillsHtml}</div>
            <div class="chart-controls-inline">${actualInfoPopoverHtml}</div>
          </div>
        </div>
        ${actualContentHtml}`;
    } else {
      const { normalized: normalizedSeries, badge } = P.getActiveSeriesAndBadge(state);
      const backtestRowsHtml = renderBacktestMetricsRowsHtml(normalizedSeries);
      const rangePillsHtml = [
        { key: "1y", label: "1Y" },
        { key: "3y", label: "3Y" },
        { key: "5y", label: "5Y" },
        { key: "10y", label: "10Y" },
        { key: "max", label: "Max" },
      ]
        .map((r) => {
          const isAct = S.ACTIVE_TIMEFRAME === r.key && !S.CUSTOM_ZOOM_WINDOW;
          return `<button type="button" class="pill-btn ${isAct ? "is-active" : ""}" data-portfolio-range="${r.key}" aria-pressed="${isAct}">${r.label}</button>`;
        })
        .join("");

      performanceBodyHtml = `
        <div class="sub-card-head">
          <div class="field-label-row">
            <h3>Historical Strategy Performance vs. Benchmarks (${escapeHtml(activeName)})</h3>
            <button type="button" class="info-popover-btn" id="btn-portfolio-comparison-info" popovertarget="portfolio-comparison-popover" aria-label="How strategy comparison returns differ from open-lot unrealized gains">ⓘ</button>
            <div id="portfolio-comparison-popover" popover="auto" class="eb-popover" aria-label="Strategy comparison methodology">
              <strong>Strategy Comparison vs. Open-Lot Unrealized Gains</strong>
              <p style="margin:0.35rem 0 0;"><strong>Shared historical window:</strong> Every strategy and benchmark row is evaluated on a time-weighted $10,000 index over the exact common date window shown in the sample badge below so newly listed ETFs never distort relative rankings.</p>
              <p style="margin:0.35rem 0 0;"><strong>Short vs. multi-year windows:</strong> Windows shorter than 1 year display cumulative total return over the window, while windows of 1 year or longer display annualized compound return (CAGR).</p>
              <p style="margin:0.35rem 0 0;"><strong>Why it differs from Unrealized ±:</strong> Strategy returns measure time-weighted index performance of the target rules, whereas <strong>Unrealized ±</strong> in Account Positions measures dollar-weighted gain above tax-lot cost basis on the shares you currently hold (excluding closed lots and cash timing).</p>
            </div>
          </div>
          <div class="chart-toolbar">
            <div class="pill-group" role="group" aria-label="Performance view mode">${perfViewPillsHtml}</div>
            <div class="pill-group" role="group" aria-label="Backtest timeframe">${rangePillsHtml}</div>
            <div class="pill-group" role="group" aria-label="Y-axis scale">${scalePillsHtml}</div>
            <div class="chart-controls-inline">
              <button type="button" class="btn btn-sm" id="btn-portfolio-reset-zoom">Reset Zoom</button>
              <button type="button" class="info-popover-btn" popovertarget="portfolio-execution-popover" aria-label="Backtest execution assumptions and metric definitions">ⓘ</button>
              <div id="portfolio-execution-popover" popover="auto" class="eb-popover" aria-label="Next-day open execution details and metric definitions">
                <strong>Next-Day Open (t + 1) Execution &amp; Metrics</strong>
                <p style="margin:0.35rem 0 0;">Trend signals computed at session t − 1 close execute at session t open with ${Number(
                  state?.user_profile?.slippage_rate_pct ?? 0.05
                ).toFixed(2)}% transition cost (configurable in Settings → Advanced Settings). Zooming or selecting a timeframe calls the 64-bit Python engine to recalculate growth, drawdowns, exposure, CAGR, volatility σ, Sharpe, Sortino, and time invested over the exact visible window.</p>
                <p style="margin:0.35rem 0 0;"><strong>Sharpe:</strong> Annual excess return above 3-month Treasury bills divided by total annual volatility σ (more return per unit of overall price swing).</p>
                <p style="margin:0.35rem 0 0;"><strong>Sortino:</strong> Annual excess return above 3-month Treasury bills divided by downside volatility across all trading days, counting positive days as zero downside (penalizes drops without penalizing upside gains).</p>
                <p style="margin:0.35rem 0 0;"><strong>Time Invested:</strong> Exposure-weighted percentage of trading days invested in risk assets rather than swept into defensive cash or short-term Treasury bills.</p>
              </div>
            </div>
          </div>
        </div>
        <div class="sample-basis-badge" id="portfolio-sample-basis-badge">${renderSampleBadgeInnerHtml(badge)}</div>
        <div id="portfolio-equity-chart" class="plotly-chart-host is-tri-panel" role="img" aria-label="Synchronized 3-panel historical growth of $10,000, underwater drawdown, and market exposure chart"></div>
        <div tabindex="0" role="region" aria-label="Portfolio vs benchmarks comparison" class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Strategy / Benchmark</th>
                <th>Rule</th>
                <th class="num-col">Annual Return (CAGR)</th>
                <th class="num-col">Volatility σ</th>
                <th class="num-col">Worst Drop</th>
                <th class="num-col">Sharpe</th>
                <th class="num-col">Sortino</th>
                <th class="num-col">Time Invested</th>
              </tr>
            </thead>
            <tbody id="portfolio-metrics-tbody">${backtestRowsHtml}</tbody>
          </table>
        </div>`;
    }

    return `<div class="sub-card-section" id="portfolio-performance-section">${performanceBodyHtml}</div>`;
  }

  function renderDriftSectionHtml(state, activeData, activeName) {
    const drift = activeData.allocation_drift || {};
    const driftRows = drift.rows || [];
    const sleeveFlagsByTicker = activeData?.wash_sale_exposure?.sleeve_flags_by_ticker || {};
    const isDriftByTaxBucket = S.DRIFT_TABLE_VIEW === "tax_buckets";

    const renderTaxBucketCellHtml = (dollarsRaw, pctRaw) => {
      const dNum = Number(dollarsRaw || 0);
      if (dNum < 0.005) return `<span class="field-hint">—</span>`;
      return `<div>${fmtCurrency(dNum)}</div><div class="field-hint">${fmtPct(Number(pctRaw || 0), 1)}</div>`;
    };

    const driftViewPillsHtml = renderPillButtonsHtml(
      [
        { key: "summary", label: "Summary" },
        { key: "tax_buckets", label: "By Tax Bucket" },
      ],
      "data-drift-view",
      S.DRIFT_TABLE_VIEW
    );

    const driftInfoPopoverHtml = `
      <button type="button" class="info-popover-btn" id="btn-drift-tax-buckets-info" popovertarget="drift-tax-buckets-popover" aria-label="How tax-bucket allocation and drift work">ⓘ</button>
      <div id="drift-tax-buckets-popover" popover="auto" class="eb-popover" aria-label="Tax-bucket allocation and drift details">
        <strong>Allocation &amp; Drift by Tax Bucket</strong>
        <p style="margin:0.35rem 0 0;"><strong>Summary:</strong> Compares each sleeve's base target weight and today's trend-adjusted target against your combined holdings in this portfolio.</p>
        <p style="margin:0.35rem 0 0;"><strong>By Tax Bucket:</strong> Shows how each sleeve and uninvested cash reserve is split across <strong>Taxable</strong>, <strong>Traditional</strong> (pre-tax IRA/401(k), including inherited Traditional IRAs), <strong>Roth</strong> (tax-free Roth IRA/401(k), including inherited Roth IRAs), and <strong>HSA</strong> accounts assigned to this portfolio—as a factual asset-location readout without prescribing per-account buy or sell orders.</p>
      </div>`;

    const driftTheadHtml = isDriftByTaxBucket
      ? `<tr>
          <th scope="col">Asset / Sleeve</th>
          <th scope="col" class="num-col">Signal Target Today</th>
          <th scope="col" class="num-col">Taxable</th>
          <th scope="col" class="num-col">Traditional</th>
          <th scope="col" class="num-col">Roth</th>
          <th scope="col" class="num-col">HSA</th>
          <th scope="col" class="num-col">Actual Total</th>
          <th scope="col" class="num-col">Drift vs. Signal</th>
        </tr>`
      : `<tr>
          <th scope="col">Asset / Sleeve</th>
          <th scope="col">Trend Rule</th>
          <th scope="col" class="num-col">Base Target %</th>
          <th scope="col" class="num-col">Signal Target Today</th>
          <th scope="col" class="num-col">Actual Register</th>
          <th scope="col" class="num-col">Drift vs. Signal</th>
        </tr>`;

    const driftTableRows = driftRows
      .map((r, idx) => {
        const dPct = Number(r.drift_pct || 0);
        const driftCls = Math.abs(dPct) >= 5.0 ? (dPct > 0 ? "drift-pos" : "drift-neg") : "";
        const signPrefix = dPct > 0.005 ? "+" : "";
        const changedBadge = r.signal_changed_today
          ? ` <span class="${Number(r.delta_exposure_pct || 0) >= 0 ? "badge-green" : "badge-red"}">Changed today</span>`
          : "";
        const rSym = String(r.ticker || "").trim().toUpperCase();
        const drWsFlag = r.wash_sale_flag || sleeveFlagsByTicker[rSym] || null;
        const drWsHtml = drWsFlag
          ? ` ${P.renderWashSaleBadgeAndPopoverHtml(drWsFlag, `drift-${rSym}-${idx}`)}`
          : "";
        const drCaWarn = r.corporate_action_warning || null;
        const drCaHtml = drCaWarn
          ? ` ${P.renderCorporateActionBadgeAndPopoverHtml(
              drCaWarn,
              `drift-${isDriftByTaxBucket ? "bucket" : "sum"}-${rSym}-${idx}`
            )}`
          : "";
        const unmappedBadge = r.is_unmapped_holding ? ' <span class="badge-muted">Unmapped</span>' : "";
        const signalTargetCellHtml = `<div><strong>${fmtPct(r.signal_adjusted_weight_pct, 1)}</strong> (${fmtCurrency(r.signal_target_dollars)})</div>${
          r.signal_status_label ? `<div class="field-hint">${escapeHtml(r.signal_status_label)}</div>` : ""
        }`;
        if (isDriftByTaxBucket) {
          return `
            <tr>
              <th scope="row">
                <div>${escapeHtml(r.ticker)}${unmappedBadge}${changedBadge}${drWsHtml}${drCaHtml}</div>
                <div class="field-hint">${escapeHtml(P.formatAssetClassLabel(r.asset_class))}</div>
              </th>
              <td class="num-col">${signalTargetCellHtml}</td>
              <td class="num-col">${renderTaxBucketCellHtml(r.taxable_dollars, r.taxable_weight_pct)}</td>
              <td class="num-col">${renderTaxBucketCellHtml(r.traditional_dollars, r.traditional_weight_pct)}</td>
              <td class="num-col">${renderTaxBucketCellHtml(r.roth_dollars, r.roth_weight_pct)}</td>
              <td class="num-col">${renderTaxBucketCellHtml(r.hsa_dollars, r.hsa_weight_pct)}</td>
              <td class="num-col"><strong>${fmtPct(r.actual_weight_pct, 1)}</strong> (${fmtCurrency(r.actual_dollars)})</td>
              <td class="num-col ${driftCls}">${signPrefix}${fmtPct(dPct, 1)} (${fmtSignedCurrency(r.drift_dollars)})</td>
            </tr>`;
        }
        return `
          <tr>
            <th scope="row">${escapeHtml(r.ticker)}${unmappedBadge}${changedBadge}${drWsHtml}${drCaHtml}</th>
            <td>
              <div>${escapeHtml(r.trend_rule_label)}</div>
              ${r.rule_details ? `<div class="field-hint">${escapeHtml(r.rule_details)}</div>` : ""}
            </td>
            <td class="num-col">${fmtPct(r.target_weight_pct, 1)}</td>
            <td class="num-col">${signalTargetCellHtml}</td>
            <td class="num-col">${fmtPct(r.actual_weight_pct, 1)} (${fmtCurrency(r.actual_dollars)})</td>
            <td class="num-col ${driftCls}">${signPrefix}${fmtPct(dPct, 1)} (${fmtSignedCurrency(r.drift_dollars)})</td>
          </tr>`;
      })
      .join("");

    const btTotals = drift.bucket_totals || {};
    const driftTfootHtml =
      isDriftByTaxBucket && driftRows.length > 0
        ? `<tfoot>
            <tr class="drift-total-row">
              <th scope="row">Portfolio Total</th>
              <td class="num-col">${fmtPct(btTotals.signal_target_total_weight_pct ?? 0, 1)} (${fmtCurrency(btTotals.signal_target_total_dollars ?? 0)})</td>
              <td class="num-col">${renderTaxBucketCellHtml(btTotals.taxable_dollars, btTotals.taxable_weight_pct)}</td>
              <td class="num-col">${renderTaxBucketCellHtml(btTotals.traditional_dollars, btTotals.traditional_weight_pct)}</td>
              <td class="num-col">${renderTaxBucketCellHtml(btTotals.roth_dollars, btTotals.roth_weight_pct)}</td>
              <td class="num-col">${renderTaxBucketCellHtml(btTotals.hsa_dollars, btTotals.hsa_weight_pct)}</td>
              <td class="num-col">${fmtPct(btTotals.actual_total_weight_pct ?? 0, 1)} (${fmtCurrency(btTotals.actual_total_dollars ?? 0)})</td>
              <td class="num-col"><span class="field-hint">—</span></td>
            </tr>
          </tfoot>`
        : "";
    const driftEmptyColspan = isDriftByTaxBucket ? 8 : 6;
    const sweepSym = P.resolveActiveDefensiveSweepTicker(state);

    return `
      <div class="sub-card-section">
        <div class="sub-card-head">
          <div>
            <h3>Target Strategy vs. Today's Signal vs. Actual Holdings</h3>
            <p class="field-hint">Compares live register balances (${fmtCurrency(drift.liquid_net_worth)} liquid in ${escapeHtml(activeName)}) against today's signal-adjusted target, including ${fmtPct(drift.defensive_cash_from_signals_pct, 1)} risk-off sweep (${escapeHtml(sweepSym === "CASH" ? "CASH" : sweepSym)}) from trend rules.</p>
          </div>
          <div class="chart-toolbar">
            <div class="pill-group" role="group" aria-label="Allocation drift view">${driftViewPillsHtml}</div>
            <div class="chart-controls-inline">
              ${driftInfoPopoverHtml}
              <span class="badge-muted" id="portfolio-active-sweep-badge">Risk-off sweep: ${escapeHtml(sweepSym === "CASH" ? "CASH (^IRX 2000+)" : sweepSym)}</span>
              <span class="${drift.needs_rebalance ? "badge-amber" : "badge-green"}">${
      drift.needs_rebalance
        ? `Max drift ${fmtPct(drift.max_abs_drift_pct, 1)} · Rebalance check`
        : `Within 5% band (max ${fmtPct(drift.max_abs_drift_pct, 1)})`
    }</span>
            </div>
          </div>
        </div>
        <div tabindex="0" role="region" aria-label="Target vs actual allocation drift" class="table-wrapper">
          <table class="data-table" id="portfolio-drift-table">
            <thead>${driftTheadHtml}</thead>
            <tbody>${driftTableRows || `<tr><td colspan="${driftEmptyColspan}">No target sleeves configured yet.</td></tr>`}</tbody>
            ${driftTfootHtml}
          </table>
        </div>
      </div>`;
  }

  function renderTradeHistoryAccordionBodyHtml(activeId, activeData) {
    const pid = String(activeId || "primary");
    const hasLoadedForPid =
      S.TRADE_HISTORY_DATA && String(S.TRADE_HISTORY_DATA.portfolio_id || "") === pid;
    const targetSleeves = Array.isArray(activeData?.target_sleeves) ? activeData.target_sleeves : [];
    const sleeveTickers = hasLoadedForPid
      ? Array.isArray(S.TRADE_HISTORY_DATA.sleeves)
        ? S.TRADE_HISTORY_DATA.sleeves
        : []
      : Array.from(
          new Set(targetSleeves.map((s) => String(s?.ticker || "").trim().toUpperCase()).filter(Boolean))
        );
    if (S.TRADE_HISTORY_SLEEVE_FILTER !== "all" && !sleeveTickers.includes(S.TRADE_HISTORY_SLEEVE_FILTER)) {
      S.TRADE_HISTORY_SLEEVE_FILTER = "all";
    }

    const sleeveOptsHtml = [
      `<option value="all" ${S.TRADE_HISTORY_SLEEVE_FILTER === "all" ? "selected" : ""}>All sleeves</option>`,
    ]
      .concat(
        sleeveTickers.map(
          (sym) => `<option value="${escapeHtml(sym)}" ${S.TRADE_HISTORY_SLEEVE_FILTER === sym ? "selected" : ""}>${escapeHtml(sym)}</option>`
        )
      )
      .join("");

    const kindOptsHtml = [
      { key: "all", label: "All trades & defensive sweeps" },
      { key: "active", label: "Active bands & exit triggers only" },
      { key: "trades", label: "Sleeve trades only" },
      { key: "sweeps", label: "Defensive sweeps only" },
    ]
      .map(
        (opt) => `<option value="${opt.key}" ${S.TRADE_HISTORY_KIND_FILTER === opt.key ? "selected" : ""}>${escapeHtml(opt.label)}</option>`
      )
      .join("");

    const summary = hasLoadedForPid ? S.TRADE_HISTORY_DATA.summary || {} : null;
    const windowNote =
      hasLoadedForPid && S.TRADE_HISTORY_DATA.start_date && S.TRADE_HISTORY_DATA.end_date
        ? `Window ${escapeHtml(S.TRADE_HISTORY_DATA.start_date)} – ${escapeHtml(S.TRADE_HISTORY_DATA.end_date)} · ${Number(summary?.active_rows || 0).toLocaleString("en-US")} active bands · ${Number(summary?.completed_trades || 0).toLocaleString("en-US")} closed trades · ${Number(summary?.sweep_periods || 0).toLocaleString("en-US")} sweep periods`
        : "Simulated per-band positions, next-close exit triggers (stop or trend), historical trades, and defensive sweep interest periods.";

    const exitTriggerPopoverHtml = `
      <button type="button" class="info-popover-btn" id="btn-trade-history-exit-trigger-info" popovertarget="trade-history-exit-trigger-popover" aria-label="How simulated exit triggers work">ⓘ</button>
      <div id="trade-history-exit-trigger-popover" popover="auto" class="eb-popover" aria-label="Simulated exit trigger details">
        <strong>Simulated End-of-Day Exit Triggers</strong>
        <p style="margin:0.35rem 0 0;"><strong>Trailing Stop:</strong> <code>peak × stop retention</code> measured from the highest daily close reached since entry (for example, <code>peak × 0.85</code> = 15% trailing drop on standard moving-average sleeves).</p>
        <p style="margin:0.35rem 0 0;"><strong>Quick Buy Stop:</strong> <code>entry × 95%</code> initial stop on fast consecutive-up-day re-entries until the trailing stop rises above it.</p>
        <p style="margin:0.35rem 0 0;"><strong>Trend:</strong> Exact daily closing price where the sleeve's moving average or smoothed annualized return crosses below its long-term moving average or Treasury bill yield hurdle.</p>
        <p style="margin:0.35rem 0 0;"><strong>3-Band Multi-Moving Average (MMA):</strong> Splits the sleeve into fast, medium, and slow 1/3 sub-sleeves, so each open 1/3 band tracks its own independent stop and trend trigger.</p>
        <p class="field-hint" style="margin:0.35rem 0 0;">Model readout only: crossing a trigger on session t's close schedules a simulated exit at the next trading day's open (t + 1), not a live broker stop order.</p>
      </div>`;

    let tbodyHtml = "";
    if (S.TRADE_HISTORY_LOADING || (S.TRADE_HISTORY_ACCORDION_OPEN && !hasLoadedForPid && !S.TRADE_HISTORY_ERROR)) {
      tbodyHtml = `<tr><td colspan="10" class="field-hint">Loading simulated trade history…</td></tr>`;
    } else if (S.TRADE_HISTORY_ERROR) {
      tbodyHtml = `<tr><td colspan="10" class="text-red">${escapeHtml(S.TRADE_HISTORY_ERROR)}</td></tr>`;
    } else if (!hasLoadedForPid) {
      tbodyHtml = `<tr><td colspan="10" class="field-hint">Expand this section to load active band exit triggers, historical trades, and defensive sweep periods.</td></tr>`;
    } else {
      const allTrades = Array.isArray(S.TRADE_HISTORY_DATA.trades) ? S.TRADE_HISTORY_DATA.trades : [];
      const filtered = allTrades.filter((row) => {
        if (S.TRADE_HISTORY_SLEEVE_FILTER !== "all" && String(row.sleeve_ticker || "") !== S.TRADE_HISTORY_SLEEVE_FILTER) {
          return false;
        }
        if (S.TRADE_HISTORY_KIND_FILTER === "active" && !row.is_active) return false;
        if (S.TRADE_HISTORY_KIND_FILTER === "trades" && row.is_sweep) return false;
        if (S.TRADE_HISTORY_KIND_FILTER === "sweeps" && !row.is_sweep) return false;
        return true;
      });

      if (filtered.length === 0) {
        tbodyHtml = `<tr><td colspan="10" class="field-hint">No simulated trades or sweep periods match the selected filter.</td></tr>`;
      } else {
        tbodyHtml = filtered
          .map((row) => {
            const retNum = Number(row.return_pct || 0);
            const retCls = retNum > 0.005 ? "text-green" : retNum < -0.005 ? "text-red" : "";
            const retSign = retNum > 0.005 ? "+" : "";
            const bandSuffix = row.band_label ? ` · ${escapeHtml(row.band_label)}` : "";
            const sleeveMeta = `${escapeHtml(row.trend_rule_label || "")}${bandSuffix} · ${fmtPct(row.portfolio_weight_pct || 0, 1)} wt`;
            const statusCls =
              row.trade_type === "PENDING_BUY" || row.trade_type === "OPEN"
                ? "badge-green"
                : row.trade_type === "PENDING_SELL"
                ? "badge-amber"
                : row.is_sweep
                ? "badge-muted"
                : "freshness-badge";
            const holdingHtml = row.is_sweep
              ? `<span class="badge-muted">${escapeHtml(row.holding_display || row.holding_ticker)} · Sweep</span>`
              : `<strong>${escapeHtml(row.holding_ticker || row.sleeve_ticker)}</strong>`;
            const priceHtml = row.is_sweep
              ? `<div>Sweep interest</div>${
                  row.annualized_yield_pct !== null && row.annualized_yield_pct !== undefined
                    ? `<div class="field-hint">${fmtPct(row.annualized_yield_pct, 2)}/yr pace</div>`
                    : ""
                }`
              : row.open_price !== null && row.open_price !== undefined && row.close_price !== null && row.close_price !== undefined
              ? `${fmtCurrencyExact(row.open_price)} → ${fmtCurrencyExact(row.close_price)}`
              : "—";
            const exitTriggerHtml =
              row.exit_trigger_price !== null && row.exit_trigger_price !== undefined
                ? `<div><strong>${fmtCurrencyExact(row.exit_trigger_price)}</strong></div><div class="field-hint">${P.formatSignedPctInline(row.exit_trigger_pct, 1)} · ${escapeHtml(row.exit_trigger_type || "")}</div>`
                : row.trade_type === "OPEN" && row.trend_rule === "none"
                ? `<span class="field-hint">Buy &amp; Hold</span>`
                : `<span class="field-hint">—</span>`;
            return `
              <tr data-trade-history-kind="${row.is_sweep ? "sweep" : "trade"}" data-trade-history-active="${row.is_active ? "true" : "false"}">
                <th scope="row"><div>${escapeHtml(row.sleeve_ticker)}</div><div class="field-hint">${sleeveMeta}</div></th>
                <td>${holdingHtml}</td>
                <td><span class="${statusCls}">${escapeHtml(row.status_label || "")}</span></td>
                <td class="register-date-cell">${escapeHtml(row.open_date || "")}</td>
                <td class="register-date-cell">${escapeHtml(row.close_date || "")}</td>
                <td class="num-col">${Number(row.duration_days || 0).toLocaleString("en-US")}</td>
                <td class="num-col">${priceHtml}</td>
                <td class="num-col ${retCls}"><strong>${retSign}${fmtPct(retNum, 2)}</strong></td>
                <td class="num-col">${exitTriggerHtml}</td>
                <td>${escapeHtml(row.reason_label || "")}</td>
              </tr>`;
          })
          .join("");
      }
    }

    return `
      <div class="sub-card-head">
        <div><p class="field-hint" id="portfolio-trade-history-subtitle">${windowNote}</p></div>
        <div class="chart-controls-inline">
          <label for="portfolio-trade-history-sleeve-filter" class="field-hint">Sleeve:</label>
          <select id="portfolio-trade-history-sleeve-filter" aria-label="Filter strategy trades by sleeve">${sleeveOptsHtml}</select>
          <label for="portfolio-trade-history-kind-filter" class="field-hint">Show:</label>
          <select id="portfolio-trade-history-kind-filter" aria-label="Filter strategy trade row type">${kindOptsHtml}</select>
        </div>
      </div>
      <div tabindex="0" role="region" aria-label="Strategy positions, exit triggers, and trade history" class="table-wrapper">
        <table class="data-table" id="portfolio-trade-history-table">
          <thead>
            <tr>
              <th scope="col">Sleeve</th>
              <th scope="col">Holding / Sweep</th>
              <th scope="col">Status</th>
              <th scope="col">Start Date</th>
              <th scope="col">End / As-Of</th>
              <th scope="col" class="num-col">Days</th>
              <th scope="col" class="num-col">Entry → Current / Exit</th>
              <th scope="col" class="num-col">Return / Interest</th>
              <th scope="col" class="num-col">Exit Trigger ${exitTriggerPopoverHtml}</th>
              <th scope="col">Detail</th>
            </tr>
          </thead>
          <tbody id="portfolio-trade-history-tbody">${tbodyHtml}</tbody>
        </table>
      </div>`;
  }

  function renderTradeHistoryAccordionHtml(activePid, activeData, activeName) {
    return `
      <details class="eb-accordion" id="portfolio-trade-history-accordion" ${S.TRADE_HISTORY_ACCORDION_OPEN ? "open" : ""}>
        <summary><span>Strategy Positions, Exit Triggers &amp; Trade History (${escapeHtml(activeName)})</span></summary>
        <div class="eb-accordion-body" id="portfolio-trade-history-body">
          ${renderTradeHistoryAccordionBodyHtml(activePid, activeData)}
        </div>
      </details>`;
  }

  function updateTradeHistoryBodyDom() {
    const bodyEl = document.getElementById("portfolio-trade-history-body");
    const state = WC.state.payload;
    if (!bodyEl || !state) return;
    const pid = P.resolveActivePortfolioId(state);
    bodyEl.innerHTML = renderTradeHistoryAccordionBodyHtml(pid, P.getActivePortfolioData(state));
    initPopovers(bodyEl);
  }

  async function ensurePortfolioTradeHistoryLoaded(portfolioId) {
    const cleanPid = String(portfolioId || P.resolveActivePortfolioId(WC.state.payload) || "primary");
    if (
      S.TRADE_HISTORY_DATA &&
      String(S.TRADE_HISTORY_DATA.portfolio_id || "") === cleanPid &&
      !S.TRADE_HISTORY_ERROR
    ) {
      updateTradeHistoryBodyDom();
      return;
    }
    const seq = ++S.TRADE_HISTORY_FETCH_SEQ;
    S.TRADE_HISTORY_LOADING = true;
    S.TRADE_HISTORY_ERROR = "";
    updateTradeHistoryBodyDom();
    try {
      const qs = new URLSearchParams({ portfolio_id: cleanPid });
      const res = await WC.api.request(`/api/portfolio/trades?${qs.toString()}`);
      if (seq !== S.TRADE_HISTORY_FETCH_SEQ) return;
      S.TRADE_HISTORY_DATA = res;
      S.TRADE_HISTORY_LOADING = false;
      updateTradeHistoryBodyDom();
    } catch (err) {
      if (seq !== S.TRADE_HISTORY_FETCH_SEQ) return;
      S.TRADE_HISTORY_LOADING = false;
      S.TRADE_HISTORY_ERROR = (err && (err.userMessage || err.message)) || String(err);
      updateTradeHistoryBodyDom();
    }
  }

  function mountActualReturnsChart(state) {
    const hostEl = document.getElementById("portfolio-actual-returns-chart");
    if (!hostEl || !window.Plotly || typeof window.Plotly.react !== "function") return;

    const effState = state || WC.state.payload;
    const activeData = P.getActivePortfolioData(effState);
    const arScopeObj = P.getActualReturnsScopeData(effState, activeData);
    const activeWin = P.resolveActualReturnsWindow(arScopeObj);
    if (!arScopeObj.has_history || !activeWin || !(activeWin.dates || []).length) return;

    const cfg = WC.viz();
    const sem = cfg.semantic || {};
    const slots = Array.isArray(cfg.strategy_slots) ? cfg.strategy_slots : [];
    const coneCfg = cfg.wealth_cone || {};
    const chartCfg = cfg.charts || {};
    const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < Number(chartCfg.compact_breakpoint_px || 520);
    const isLog = S.PORTFOLIO_CHART_SCALE === "log";
    const tickSize = isCompact ? Number(chartCfg.font_size_compact || 10) : Number(chartCfg.font_size_desktop || 11);
    const legendSize = isCompact ? Number(chartCfg.legend_font_size_compact || 9.5) : Number(chartCfg.legend_font_size_desktop || 11);
    const primaryWidth = Number(chartCfg.primary_line_width || 2.8);
    const secondaryWidth = Number(chartCfg.secondary_line_width || 1.8);

    const dates = activeWin.dates || [];
    const portVals = (activeWin.portfolio_values || []).map((v) => Number(v || 0));
    const invVals = (activeWin.net_invested_values || []).map((v) => Number(v || 0));
    const spyVals = (activeWin.spy_matched_values || []).map((v) => Number(v || 0));
    const c60Vals = (activeWin.classic_60_40_matched_values || []).map((v) => Number(v || 0));

    const LOG_FLOOR = 100;
    const allPositive = [...portVals, ...invVals, ...spyVals, ...c60Vals].filter(
      (v) => Number.isFinite(v) && v > 0
    );
    const useLog = isLog && allPositive.length > 0;
    const hasDepleted = [...portVals, ...spyVals, ...c60Vals].some(
      (v) => !Number.isFinite(v) || v <= 0
    );
    const hasNonPosNetInvested = invVals.some((v) => !Number.isFinite(v) || v <= 0);
    const hasClampedFloor =
      hasDepleted || hasNonPosNetInvested || allPositive.some((v) => v < LOG_FLOOR);
    const minPos = allPositive.length ? Math.max(LOG_FLOOR, Math.min(...allPositive)) : 1000;
    const maxPos = allPositive.length ? Math.max(LOG_FLOOR * 10, Math.max(...allPositive)) : 100000;
    const toPlotY = (arr) =>
      arr.map((v) => {
        const num = Number(v || 0);
        return useLog ? (num > 0 ? num : LOG_FLOOR) : num;
      });
    const toDepletableHover = (arr) =>
      arr.map((v) => {
        const num = Number(v || 0);
        return num <= 0 ? "$0 (Depleted)" : fmtCurrency(num);
      });
    const toSignedHover = (arr) =>
      arr.map((v) => {
        const num = Number(v || 0);
        return num < 0 ? `-${fmtCurrency(Math.abs(num))}` : fmtCurrency(num);
      });

    const traces = [
      {
        type: "scatter",
        mode: "lines",
        name: "My Actual Portfolio",
        x: dates,
        y: toPlotY(portVals),
        customdata: toDepletableHover(portVals),
        line: { color: slots[0] || sem.accent, width: primaryWidth },
        hovertemplate: "My Actual Portfolio: %{customdata}<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Net Invested Capital",
        x: dates,
        y: toPlotY(invVals),
        customdata: toSignedHover(invVals),
        line: { color: sem.text_muted || slots[4], width: secondaryWidth, dash: "dash" },
        hovertemplate: "Net Invested Capital: %{customdata}<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Cash-Flow-Matched S&P 500 (SPY)",
        x: dates,
        y: toPlotY(spyVals),
        customdata: toDepletableHover(spyVals),
        line: { color: slots[1] || sem.green, width: secondaryWidth },
        hovertemplate: "Matched S&P 500 (SPY): %{customdata}<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Cash-Flow-Matched Classic 60/40",
        x: dates,
        y: toPlotY(c60Vals),
        customdata: toDepletableHover(c60Vals),
        line: { color: slots[2] || sem.amber, width: secondaryWidth, dash: "dot" },
        hovertemplate: "Matched Classic 60/40: %{customdata}<extra></extra>",
      },
    ];

    const yaxisCfg = useLog
      ? {
          ...WC.charts.buildCleanLogCurrencyAxis(minPos, maxPos, {
            hasDepleted,
            hasClampedFloor,
            floorDollars: LOG_FLOOR,
          }),
          tickfont: { size: tickSize },
        }
      : { type: "linear", tickprefix: "$", gridcolor: coneCfg.grid_color || "", tickfont: { size: tickSize } };

    const layout = {
      margin: { l: isCompact ? 52 : 66, r: isCompact ? 10 : 18, t: isCompact ? 68 : 48, b: 34 },
      height: isCompact ? 340 : 380,
      paper_bgcolor: coneCfg.paper_bgcolor,
      plot_bgcolor: coneCfg.plot_bgcolor,
      hovermode: "x unified",
      showlegend: true,
      legend: { orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "left", x: 0, font: { size: legendSize } },
      xaxis: { gridcolor: coneCfg.grid_subtle || coneCfg.grid_color || "", tickfont: { size: tickSize } },
      yaxis: yaxisCfg,
    };

    window.Plotly.react(hostEl, traces, WC.charts.withBrandStamp(layout), { responsive: true, displayModeBar: false });
  }

  function mountCharts(state) {
    const effState = state || WC.state.payload;
    const activeData = P.getActivePortfolioData(effState);
    if (
      effState?.market_price_freshness?.requires_initial_eod_sync ||
      effState?.widgets?.portfolio_vs_alternatives?.requires_initial_eod_sync ||
      activeData?.requires_initial_eod_sync
    ) {
      return;
    }
    if (S.PORTFOLIO_PERF_VIEW === "actual") {
      mountActualReturnsChart(state);
      return;
    }
    const hostEl = document.getElementById("portfolio-equity-chart");
    if (!hostEl || !window.Plotly || typeof window.Plotly.react !== "function") return;

    const { normalized } = P.getActiveSeriesAndBadge(effState);
    const series = (normalized || []).slice(0, 5);
    if (series.length === 0) {
      hostEl.innerHTML =
        '<p class="field-hint">Add target sleeves or investment positions to view historical backtest curves.</p>';
      return;
    }

    const cfg = WC.viz();
    const slots = Array.isArray(cfg.strategy_slots) ? cfg.strategy_slots : [];
    const coneCfg = cfg.wealth_cone || {};
    const chartCfg = cfg.charts || {};
    const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < Number(chartCfg.compact_breakpoint_px || 520);
    const isLog = S.PORTFOLIO_CHART_SCALE === "log";
    const tickSize = isCompact ? Number(chartCfg.font_size_compact || 10) : Number(chartCfg.font_size_desktop || 11);
    const legendSize = isCompact ? Number(chartCfg.legend_font_size_compact || 9.5) : Number(chartCfg.legend_font_size_desktop || 11);
    const primaryWidth = Number(chartCfg.primary_line_width || 2.8);
    const secondaryWidth = Number(chartCfg.secondary_line_width || 1.8);
    const ddFillAlpha = Number(coneCfg.drawdown_fill_alpha ?? chartCfg.drawdown_fill_alpha ?? 0.12);
    const ddFillColor = WC.rgba(coneCfg.drawdown_fill || slots[0], ddFillAlpha);
    const expFillColor = WC.rgba(slots[0] || coneCfg.drawdown_fill, ddFillAlpha);

    const traces = [];
    const allEqVals = [];
    const allDdVals = [];

    series.forEach((p, idx) => {
      const color = slots[idx % slots.length];
      const dash = idx > 1 ? "dot" : "solid";
      const startTag = p.is_truncated_window && p.window_start ? ` · from ${String(p.window_start).slice(0, 7)}` : "";
      const rawEqValues = (p.growth || []).map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
      const eqValues = isLog ? rawEqValues.map((v) => (v <= 0 ? 100 : v)) : rawEqValues;
      allEqVals.push(...eqValues);
      traces.push({
        type: "scatter", mode: "lines",
        name: `${escapePlotlyText(p.name)} (${escapePlotlyText(p.trend_rule)}${escapePlotlyText(startTag)})`,
        legendgroup: `port_${idx}`, x: p.dates, y: eqValues, xaxis: "x", yaxis: "y",
        line: { color, width: idx === 0 ? primaryWidth : secondaryWidth, dash },
        hovertemplate: `${escapePlotlyText(p.name)}: $%{y:,.0f}<extra></extra>`,
      });
    });

    series.forEach((p, idx) => {
      const color = slots[idx % slots.length];
      const dash = idx > 1 ? "dot" : "solid";
      const ddValues = (p.drawdown || []).map((v) => Math.min(0, Math.max(-100, Number(v || 0))));
      allDdVals.push(...ddValues);
      const ddTrace = {
        type: "scatter", mode: "lines", name: `${escapePlotlyText(p.name)} Drawdown`,
        legendgroup: `port_${idx}`, showlegend: false, x: p.dates, y: ddValues, xaxis: "x", yaxis: "y2",
        line: { color, width: idx === 0 ? Math.max(2.0, primaryWidth - 0.6) : Math.max(1.4, secondaryWidth - 0.3), dash },
        hovertemplate: `${escapePlotlyText(p.name)} Drawdown: %{y:.1f}%<extra></extra>`,
      };
      if (idx === 0) {
        ddTrace.fill = "tozeroy";
        ddTrace.fillcolor = ddFillColor;
      }
      traces.push(ddTrace);
    });

    series.forEach((p, idx) => {
      const color = slots[idx % slots.length];
      const dash = idx > 1 ? "dot" : "solid";
      const expValues = (p.exposure || []).map((v) => Math.min(100, Math.max(0, Number(v ?? 100))));
      const expTrace = {
        type: "scatter", mode: "lines", name: `${escapePlotlyText(p.name)} Exposure`,
        legendgroup: `port_${idx}`, showlegend: false, x: p.dates, y: expValues, xaxis: "x", yaxis: "y3",
        line: { color, width: idx === 0 ? Math.max(2.0, primaryWidth - 0.6) : Math.max(1.3, secondaryWidth - 0.4), dash, shape: "hv" },
        hovertemplate: `${escapePlotlyText(p.name)} Invested: %{y:.0f}%<extra></extra>`,
      };
      if (idx === 0) {
        expTrace.fill = "tozeroy";
        expTrace.fillcolor = expFillColor;
      }
      traces.push(expTrace);
    });

    const posEqVals = allEqVals.filter((v) => Number.isFinite(v) && v > 0);
    const minEq = posEqVals.length ? Math.min(...posEqVals) : 5000;
    const maxEq = posEqVals.length ? Math.max(...posEqVals) : 50000;
    const eqLogStops = [
      1000, 2500, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000, 5000000,
    ].filter((s) => s >= Math.max(1000, minEq * 0.75) && s <= Math.max(20000, maxEq * 1.35));
    if (eqLogStops.length < 2) eqLogStops.push(5000, 10000, 25000, 50000);
    const fmtEqStop = (v) => {
      if (v >= 1000000) return "$" + (v % 1000000 === 0 ? (v / 1000000).toFixed(0) : (v / 1000000).toFixed(1)) + "M";
      if (v >= 1000 && v % 1000 === 0) return "$" + Math.round(v / 1000) + "k";
      return "$" + v.toLocaleString("en-US");
    };

    const minDd = allDdVals.length ? Math.min(...allDdVals) : -50;
    const ddFloor = Math.max(-100, Math.min(-10, Math.floor((minDd - 5) / 10) * 10));
    const gridColor = coneCfg.grid_color || "";
    const gridSubtle = coneCfg.grid_subtle || gridColor;
    const zeroLineColor = coneCfg.zero_line_color || gridColor;
    const annColor = coneCfg.annotation_color || "";
    const eqAxisTitle = { text: isCompact ? "Growth ($10k)" : "Growth of $10,000", font: { size: tickSize } };

    const layout = {
      margin: { l: isCompact ? 50 : 66, r: isCompact ? 10 : 18, t: isCompact ? 82 : 58, b: 36 },
      height: isCompact ? 800 : 760,
      paper_bgcolor: coneCfg.paper_bgcolor,
      plot_bgcolor: coneCfg.plot_bgcolor,
      hovermode: "x unified",
      legend: { orientation: "h", yanchor: "bottom", y: isCompact ? 1.03 : 1.04, xanchor: "left", x: 0, font: { size: legendSize } },
      xaxis: {
        anchor: "y3", autorange: true, gridcolor: gridSubtle, tickfont: { size: tickSize },
        showspikes: true, spikemode: "across", spikesnap: "cursor", spikethickness: 1, spikedash: "dot",
      },
      yaxis: isLog
        ? { domain: [0.56, 1.0], type: "log", tickmode: "array", tickvals: eqLogStops, ticktext: eqLogStops.map(fmtEqStop), gridcolor: gridColor, tickfont: { size: tickSize }, title: eqAxisTitle }
        : { domain: [0.56, 1.0], type: "linear", tickprefix: "$", gridcolor: gridColor, tickfont: { size: tickSize }, title: eqAxisTitle },
      yaxis2: {
        domain: [0.26, 0.48], anchor: "x", type: "linear", range: [ddFloor, 2], ticksuffix: "%",
        zeroline: true, zerolinecolor: zeroLineColor, gridcolor: gridColor, tickfont: { size: tickSize },
        title: { text: isCompact ? "Drawdown" : "Drawdown (%)", font: { size: tickSize } },
      },
      yaxis3: {
        domain: [0.0, 0.18], anchor: "x", type: "linear", range: [-2, 105], ticksuffix: "%",
        zeroline: true, zerolinecolor: zeroLineColor, gridcolor: gridColor, tickfont: { size: tickSize },
        title: { text: isCompact ? "Exposure" : "Invested (%)", font: { size: tickSize } },
      },
      annotations: [
        { text: isCompact ? "Growth of $10,000" : "Panel 1: Growth of $10,000", xref: "paper", yref: "paper", x: 0, y: 1.01, xanchor: "left", yanchor: "bottom", showarrow: false, font: { size: tickSize, color: annColor } },
        { text: "Panel 2: Underwater Drawdown (%)", xref: "paper", yref: "paper", x: 0, y: 0.495, xanchor: "left", yanchor: "bottom", showarrow: false, font: { size: tickSize, color: annColor } },
        { text: "Panel 3: Market Exposure (% Invested)", xref: "paper", yref: "paper", x: 0, y: 0.195, xanchor: "left", yanchor: "bottom", showarrow: false, font: { size: tickSize, color: annColor } },
      ],
    };

    S.IS_PROGRAMMATIC_RELAYOUT = true;
    Promise.resolve(
      window.Plotly.react(hostEl, traces, WC.charts.withBrandStamp(layout), { responsive: true, displayModeBar: false })
    ).finally(() => {
      S.IS_PROGRAMMATIC_RELAYOUT = false;
    });

    if (typeof hostEl.removeAllListeners === "function") hostEl.removeAllListeners("plotly_relayout");
    if (typeof hostEl.on === "function") {
      hostEl.on("plotly_relayout", (ev) => {
        if (S.IS_PROGRAMMATIC_RELAYOUT || !ev) return;
        if (ev["xaxis.autorange"] === true) {
          if (S.BACKTEST_ZOOM_DEBOUNCE_TIMER) {
            clearTimeout(S.BACKTEST_ZOOM_DEBOUNCE_TIMER);
            S.BACKTEST_ZOOM_DEBOUNCE_TIMER = null;
          }
          S.ACTIVE_TIMEFRAME = "max";
          S.CUSTOM_ZOOM_WINDOW = null;
          fetchBacktestWindow(P.resolveActivePortfolioId(WC.state.payload), null, null);
          return;
        }
        const r0 = ev["xaxis.range[0]"] ?? (Array.isArray(ev["xaxis.range"]) ? ev["xaxis.range"][0] : null);
        const r1 = ev["xaxis.range[1]"] ?? (Array.isArray(ev["xaxis.range"]) ? ev["xaxis.range"][1] : null);
        if (r0 && r1) {
          const startIso = String(r0).slice(0, 10);
          const endIso = String(r1).slice(0, 10);
          if (/^\d{4}-\d{2}-\d{2}$/.test(startIso) && /^\d{4}-\d{2}-\d{2}$/.test(endIso)) {
            if (S.BACKTEST_ZOOM_DEBOUNCE_TIMER) clearTimeout(S.BACKTEST_ZOOM_DEBOUNCE_TIMER);
            S.BACKTEST_ZOOM_DEBOUNCE_TIMER = setTimeout(() => {
              S.BACKTEST_ZOOM_DEBOUNCE_TIMER = null;
              fetchBacktestWindow(P.resolveActivePortfolioId(WC.state.payload), startIso, endIso, { isCustomZoom: true });
            }, 250);
          }
        }
      });
    }
  }

  function refreshActiveToolbarPillsDom() {
    document.querySelectorAll("[data-portfolio-range]").forEach((btn) => {
      const isAct = !S.CUSTOM_ZOOM_WINDOW && btn.getAttribute("data-portfolio-range") === S.ACTIVE_TIMEFRAME;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-pressed", isAct ? "true" : "false");
    });
    document.querySelectorAll("[data-portfolio-scale]").forEach((btn) => {
      const isAct = btn.getAttribute("data-portfolio-scale") === S.PORTFOLIO_CHART_SCALE;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-pressed", isAct ? "true" : "false");
    });
  }

  async function fetchBacktestWindow(portfolioId, startIso, endIso, opts = {}) {
    const seq = ++S.BACKTEST_FETCH_SEQ;
    const params = new URLSearchParams();
    params.set("portfolio_id", String(portfolioId || "primary"));
    if (startIso) params.set("start", String(startIso));
    if (endIso) params.set("end", String(endIso));
    try {
      const res = await WC.api.request(`/api/portfolio/backtest?${params.toString()}`);
      if (seq !== S.BACKTEST_FETCH_SEQ) return;
      if (opts && opts.isCustomZoom && startIso && endIso) {
        S.CUSTOM_ZOOM_WINDOW = { start: String(startIso), end: String(endIso) };
      }
      S.BACKTEST_WINDOW_DATA = res;
      S.LAST_BACKTEST_INVALIDATION_SIG = P.computePortfolioBacktestSig(WC.state.payload);
      S.LAST_PROFILE_BACKTEST_SIG = P.computeProfileBacktestSig(WC.state.payload?.user_profile);
      if (WC.state.activeTab === "portfolios") {
        const { normalized, badge } = P.getActiveSeriesAndBadge(WC.state.payload);
        const badgeEl = document.getElementById("portfolio-sample-basis-badge");
        if (badgeEl) badgeEl.innerHTML = renderSampleBadgeInnerHtml(badge);
        const tbodyEl = document.getElementById("portfolio-metrics-tbody");
        if (tbodyEl) tbodyEl.innerHTML = renderBacktestMetricsRowsHtml(normalized);
        refreshActiveToolbarPillsDom();
        mountCharts(WC.state.payload);
      }
    } catch (err) {
      if (seq !== S.BACKTEST_FETCH_SEQ) return;
      showNotice((err && (err.userMessage || err.message)) || String(err), true);
      if (WC.state.activeTab === "portfolios" && WC.state.payload) {
        refreshActiveToolbarPillsDom();
        const hostEl = document.getElementById("portfolio-equity-chart");
        const { normalized, badge } = P.getActiveSeriesAndBadge(WC.state.payload);
        const targetSeries = (normalized || []).find((s) => s.is_target) || (normalized || [])[0];
        const spanDates = targetSeries?.dates || [];
        const snapStart = spanDates.length >= 2 ? spanDates[0] : badge?.start_date;
        const snapEnd = spanDates.length >= 2 ? spanDates[spanDates.length - 1] : badge?.end_date;
        if (hostEl && window.Plotly && typeof window.Plotly.relayout === "function") {
          S.IS_PROGRAMMATIC_RELAYOUT = true;
          const relayoutUpdate =
            snapStart && snapEnd ? { "xaxis.range": [String(snapStart), String(snapEnd)] } : { "xaxis.autorange": true };
          Promise.resolve(window.Plotly.relayout(hostEl, relayoutUpdate)).finally(() => {
            S.IS_PROGRAMMATIC_RELAYOUT = false;
          });
        }
      }
    }
  }

  Object.assign(P, {
    renderSampleBadgeInnerHtml,
    renderBacktestMetricsRowsHtml,
    renderPerformanceSectionHtml,
    renderDriftSectionHtml,
    renderTradeHistoryAccordionBodyHtml,
    renderTradeHistoryAccordionHtml,
    updateTradeHistoryBodyDom,
    ensurePortfolioTradeHistoryLoaded,
    mountActualReturnsChart,
    mountCharts,
    refreshActiveToolbarPillsDom,
    fetchBacktestWindow,
  });
})();
