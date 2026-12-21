/**
 * Ebenezer Money Portfolios Market Strip, Highlights, Comparison & Positions (`portfolios/port_market_and_positions.js`)
 *
 * Renders Market & Holdings Today (price freshness bar, headline metrics, SVG sparkline
 * strip, Today's Trade Highlights), Tracked Portfolios Side-by-Side comparison, Cold-Boot
 * EOD sync card, Current Investment Positions table with 30-day IRC §1091 wash-sale
 * popovers/cooling-off banner, and CSV positions export.
 *
 * Zero raw hex or hardcoded rgba literals; zero financial math in JavaScript.
 */

(function () {
  "use strict";

  const WC = window.WC;
  const P = WC?.portfolios;
  if (!WC || !P) {
    throw new Error("port_state_and_helpers.js must load before port_market_and_positions.js");
  }

  const S = P.state;
  const {
    escapeHtml,
    currency: fmtCurrency,
    currencyExact: fmtCurrencyExact,
    signedCurrency: fmtSignedCurrency,
    signedCurrencyExact: fmtSignedCurrencyExact,
    shares: fmtShares,
    pct: fmtPct,
  } = WC.fmt;
  const { withGlobalBusy, showNotice } = WC.ui;
  const { getOwnerLabels } = WC.domain;

  function buildSparklineSvg(closes, strokeColor, prevClose = null, xFracs = null) {
    const cfg = WC.viz();
    const charts = cfg.charts || {};
    const coneCfg = cfg.wealth_cone || {};
    const zeroColor = coneCfg.zero_line_color || strokeColor;
    const strokeWidth = Number(charts.sparkline_stroke_width || 1.8);
    const fillAlpha = Number(charts.sparkline_fill_alpha ?? 0.12);
    const fillColor = WC.rgba(strokeColor, fillAlpha);
    const w = 72;
    const h = 28;
    const hasPrev =
      prevClose !== null && prevClose !== undefined && Number.isFinite(Number(prevClose));

    const nums = (Array.isArray(closes) ? closes : [])
      .map((v) => Number(v))
      .filter((v) => Number.isFinite(v));
    if (nums.length === 0) {
      if (hasPrev) {
        return `<svg class="sparkline-card-svg" viewBox="0 0 ${w} ${h}" aria-hidden="true" data-sparkline-ref-y="14"><line x1="2" y1="14" x2="${w - 2}" y2="14" stroke="${escapeHtml(zeroColor)}" stroke-width="1" stroke-dasharray="2 2" /></svg>`;
      }
      return `<svg class="sparkline-card-svg" viewBox="0 0 ${w} ${h}" aria-hidden="true"></svg>`;
    }

    const rawFracs =
      Array.isArray(xFracs) && xFracs.length === nums.length
        ? xFracs.map((f) => Number(f))
        : null;
    const pts = nums.length === 1 ? [nums[0], nums[0]] : nums;
    let fracPts;
    if (nums.length === 1) {
      const f0 =
        rawFracs && Number.isFinite(rawFracs[0])
          ? Math.min(1, Math.max(0, rawFracs[0]))
          : 0;
      fracPts = [f0, f0];
    } else if (rawFracs && rawFracs.every((f) => Number.isFinite(f))) {
      fracPts = rawFracs.map((f) => Math.min(1, Math.max(0, f)));
    } else {
      fracPts = pts.map((_, i) => i / (pts.length - 1));
    }

    const refVal = hasPrev ? Number(prevClose) : pts[0];
    const minVal = Math.min(refVal, ...pts);
    const maxVal = Math.max(refVal, ...pts);
    const span = maxVal - minVal;
    const padY = 3;
    const usableH = h - padY * 2;
    const mapY = (v) =>
      span > 1e-12 ? padY + (1 - (v - minVal) / span) * usableH : h / 2;

    const coords = pts.map((v, i) => {
      const x = 2 + fracPts[i] * (w - 4);
      const y = mapY(v);
      return [Number(x.toFixed(1)), Number(y.toFixed(1))];
    });
    if (coords.length >= 2 && coords[coords.length - 1][0] - coords[0][0] < 1.5) {
      coords[coords.length - 1][0] = Number(Math.min(w - 2, coords[0][0] + 1.5).toFixed(1));
    }
    const polylinePts = coords.map(([x, y]) => `${x},${y}`).join(" ");
    const baseY = Number(Math.min(h - 2, Math.max(2, mapY(refVal))).toFixed(1));
    const polyAreaPts = [
      `${coords[0][0]},${baseY}`,
      ...coords.map(([x, y]) => `${x},${y}`),
      `${coords[coords.length - 1][0]},${baseY}`,
    ].join(" ");
    const lastPt = coords[coords.length - 1];

    return `
      <svg class="sparkline-card-svg" viewBox="0 0 ${w} ${h}" aria-hidden="true" data-sparkline-ref-y="${baseY}">
        <line x1="2" y1="${baseY}" x2="${w - 2}" y2="${baseY}" stroke="${escapeHtml(zeroColor)}" stroke-width="1" stroke-dasharray="2 2" />
        <polygon points="${polyAreaPts}" fill="${escapeHtml(fillColor)}" />
        <polyline points="${polylinePts}" fill="none" stroke="${escapeHtml(strokeColor)}" stroke-width="${strokeWidth}" stroke-linecap="round" stroke-linejoin="round" />
        <circle cx="${lastPt[0]}" cy="${lastPt[1]}" r="2.2" fill="${escapeHtml(strokeColor)}" />
      </svg>
    `;
  }

  function renderPriceFreshnessBarHtml(st) {
    const fresh =
      st?.market_price_freshness ||
      st?.widgets?.portfolio_vs_alternatives?.market_price_freshness ||
      st?.widgets?.sync_and_polling_status?.market_price_freshness ||
      null;
    if (!fresh) return "";
    const statusState = String(fresh.status_state || "current");
    const badgeCls = statusState === "current" ? "badge-green" : "badge-amber";
    const latestDate = String(fresh.latest_eod_date || "").trim();
    const pricesThroughText =
      String(fresh.prices_through_label || "").trim() ||
      (latestDate ? `Prices through ${latestDate}` : "Prices through —");
    const localPollAt = String(fresh.last_market_poll_local || "").trim();
    const rawPollAt = String(fresh.last_market_poll_at || "").trim();
    const formattedPollAt =
      localPollAt ||
      (rawPollAt ? rawPollAt.replace("T", " ").replace(/\.\d+Z$/, "Z") : "Not yet refreshed");
    const eodScheduleLabel = String(fresh.eod_schedule_label || "").trim();
    const badgeLabel = String(
      fresh.status_badge_label || (statusState === "current" ? "Current" : "Stale")
    );
    const detailText = String(fresh.status_detail || "").trim();
    return `
      <div
        class="portfolio-price-freshness ${statusState === "stale" ? "is-stale" : ""}"
        id="portfolio-price-freshness"
        data-freshness-state="${escapeHtml(statusState)}"
        role="status"
      >
        <div class="portfolio-price-freshness-main">
          <span class="portfolio-price-freshness-through" id="portfolio-prices-through"><strong>${escapeHtml(
            pricesThroughText
          )}</strong></span>
          <span class="portfolio-price-freshness-sep" aria-hidden="true">·</span>
          <span class="portfolio-price-freshness-updated" id="portfolio-prices-updated">Last EOD sync: ${escapeHtml(
            formattedPollAt
          )}</span>
          <span class="${badgeCls}" id="portfolio-prices-status-badge">${escapeHtml(
      badgeLabel
    )}</span>
        </div>
        ${
          eodScheduleLabel
            ? `<div class="field-hint portfolio-price-freshness-detail" id="portfolio-eod-schedule">${escapeHtml(
                eodScheduleLabel
              )}</div>`
            : ""
        }
        ${
          statusState !== "current" && detailText
            ? `<div class="field-hint portfolio-price-freshness-detail" id="portfolio-prices-detail">${escapeHtml(
                detailText
              )}</div>`
            : ""
        }
      </div>
    `;
  }

  function renderMarketStripHtml(state) {
    const strip = state?.market_strip || [];
    if (strip.length === 0) {
      return `<p class="field-hint">Market quotes load automatically after local price seeding.</p>`;
    }
    const sem = WC.viz().semantic || {};
    const greenHex = sem.green || sem.accent;
    const redHex = sem.red || sem.accent;
    const mutedHex = sem.text_muted || sem.text_main;

    const cardsHtml = strip
      .map((item) => {
        const isYield = Boolean(item.is_yield_index);
        const hasPrice = item.last_price !== null && item.last_price !== undefined;
        const hasDelta = item.change_dollars !== null && item.change_dollars !== undefined;
        const deltaNum = hasDelta ? Number(item.change_dollars) : 0;
        const pctNum =
          item.change_pct !== null && item.change_pct !== undefined
            ? Number(item.change_pct)
            : 0;
        const isUp = hasDelta && deltaNum > 1e-6;
        const isDown = hasDelta && deltaNum < -1e-6;
        const strokeColor = isUp ? greenHex : isDown ? redHex : mutedHex;
        const deltaCls = isUp ? "text-green" : isDown ? "text-red" : "field-hint";

        const priceText = !hasPrice
          ? "—"
          : isYield
          ? `${Number(item.last_price).toFixed(2)}%`
          : fmtCurrencyExact(item.last_price);

        let deltaText = "—";
        if (hasDelta) {
          const pctSign = pctNum > 0 ? "+" : "";
          if (isYield) {
            const dSign = deltaNum > 0 ? "+" : "";
            deltaText = `${dSign}${deltaNum.toFixed(2)} pts (${pctSign}${pctNum.toFixed(2)}%)`;
          } else {
            deltaText = `${fmtSignedCurrencyExact(deltaNum)} (${pctSign}${pctNum.toFixed(2)}%)`;
          }
        }

        return `
          <div class="sparkline-card" data-market-ticker="${escapeHtml(item.ticker)}" data-sparkline-source="${escapeHtml(item.sparkline_source || "")}">
            <div class="sparkline-card-meta">
              <div class="sparkline-card-ticker">${escapeHtml(item.ticker)} <span class="field-hint" style="font-weight:400;">${escapeHtml(item.name || "")}</span></div>
              <div class="sparkline-card-price">${escapeHtml(priceText)}</div>
              <div class="sparkline-card-delta ${deltaCls}">${escapeHtml(deltaText)}</div>
            </div>
            ${buildSparklineSvg(
              item.sparkline_closes || [],
              strokeColor,
              item.prev_close,
              item.sparkline_x_fracs
            )}
          </div>
        `;
      })
      .join("");

    return `<div class="market-strip" id="portfolio-market-strip">${cardsHtml}</div>`;
  }

  function renderHoldingsHeadlineHtml(state, activeData, trackedList) {
    const pid = P.resolveActivePortfolioId(state);
    const compRow = trackedList.find((p) => String(p.id) === pid) || {};
    const nwBuckets = state?.widgets?.net_worth_buckets || {};

    const portBal = Number(activeData.liquid_balance ?? compRow.liquid_balance ?? 0);
    const rawPortDay =
      activeData.today_change_dollars !== undefined
        ? activeData.today_change_dollars
        : compRow.today_change_dollars;
    const rawPortDayPct =
      activeData.today_change_pct !== undefined
        ? activeData.today_change_pct
        : compRow.today_change_pct;
    const hasPortDay = rawPortDay !== null && rawPortDay !== undefined;
    const portDayChg = hasPortDay ? Number(rawPortDay) : 0;
    const portDayPct =
      rawPortDayPct !== null && rawPortDayPct !== undefined ? Number(rawPortDayPct) : 0;
    const portUnr = Number(
      activeData.total_unrealized_gain ?? compRow.total_unrealized_gain ?? 0
    );
    const portUnrPct = Number(
      activeData.total_unrealized_gain_pct ?? compRow.total_unrealized_gain_pct ?? 0
    );
    const portName = String(activeData.name || compRow.name || "Primary Portfolio");

    const dayCls = portDayChg >= 0 ? "text-green" : "text-red";
    const unrCls = portUnr >= 0 ? "text-green" : "text-red";
    const portDayHtml = hasPortDay
      ? `<span class="${dayCls}"><strong>Today's ±:</strong> ${fmtSignedCurrency(portDayChg)} (${P.formatSignedPctInline(portDayPct, 2)})</span>`
      : `<span class="field-hint"><strong>Today's ±:</strong> —</span>`;

    let householdHtml = "";
    if (trackedList.length > 1) {
      const hhBal = Number(nwBuckets.liquid_net_worth ?? 0);
      const hasHhDay =
        nwBuckets.today_change_dollars !== null && nwBuckets.today_change_dollars !== undefined;
      const hhDay = hasHhDay ? Number(nwBuckets.today_change_dollars) : 0;
      const hhDayPct =
        nwBuckets.today_change_pct !== null && nwBuckets.today_change_pct !== undefined
          ? Number(nwBuckets.today_change_pct)
          : 0;
      const hhUnr = Number(nwBuckets.total_unrealized_gain ?? 0);
      const hhUnrPct = Number(nwBuckets.total_unrealized_gain_pct ?? 0);
      const hhDayHtml = hasHhDay
        ? `<span class="${hhDay >= 0 ? "text-green" : "text-red"}">Today's ± ${fmtSignedCurrency(hhDay)} (${P.formatSignedPctInline(hhDayPct, 2)})</span>`
        : `<span class="field-hint">Today's ± —</span>`;
      householdHtml = `
        <div class="portfolio-headline-metrics">
          <span class="field-hint">Household total (${trackedList.length} portfolios): <strong>${fmtCurrency(hhBal)}</strong></span>
          ${hhDayHtml}
          <span class="${hhUnr >= 0 ? "text-green" : "text-red"}">Unrealized ± ${fmtSignedCurrency(hhUnr)} (${P.formatSignedPctInline(hhUnrPct, 1)})</span>
        </div>
      `;
    }

    return `
      <div class="portfolio-headline-strip" id="portfolio-holdings-headline">
        <div class="portfolio-headline-metrics">
          <span><strong>${escapeHtml(portName)}:</strong> ${fmtCurrency(portBal)}</span>
          ${portDayHtml}
          <span class="${unrCls}"><strong>Unrealized ±:</strong> ${fmtSignedCurrency(portUnr)} (${P.formatSignedPctInline(portUnrPct, 1)})</span>
        </div>
        ${householdHtml}
      </div>
    `;
  }

  function renderWashSaleBadgeAndPopoverHtml(flag, uniqueSuffix) {
    if (!flag || typeof flag !== "object") return "";
    const safeId =
      "wash-sale-pop-" + String(uniqueSuffix || "item").replace(/[^a-zA-Z0-9_-]/g, "-");
    const badgeLbl = String(flag.badge_label || "30d Wash-Sale Overlap");
    const sym = String(flag.ticker || "");
    const desc = String(flag.description || "");
    return `
      <span class="wash-sale-inline-wrap">
        <span class="wash-sale-badge">${escapeHtml(badgeLbl)}</span>
        <button
          type="button"
          class="info-popover-btn"
          data-wash-sale-popover="${escapeHtml(flag.case || "overlap")}"
          popovertarget="${escapeHtml(safeId)}"
          aria-label="30-day wash-sale window details for ${escapeHtml(sym || "position")}"
        >ⓘ</button>
        <div
          id="${escapeHtml(safeId)}"
          popover="auto"
          class="eb-popover"
          aria-label="30-day wash-sale window details"
        >
          <strong>30-Day Cross-Account Wash-Sale Window (${escapeHtml(sym)})</strong>
          <p style="margin:0.35rem 0 0;">${escapeHtml(desc)}</p>
          <p class="field-hint" style="margin:0.35rem 0 0;">
            IRC §1091 compares taxable sales at a loss against purchases and dividend reinvestments across all household accounts (including IRAs, Roth IRAs, and HSAs) within 30 days before or after the sale date.
          </p>
        </div>
      </span>
    `;
  }

  function renderCorporateActionBadgeAndPopoverHtml(warning, uniqueSuffix) {
    if (!warning || typeof warning !== "object") return "";
    const safeId =
      "corporate-action-pop-" +
      String(uniqueSuffix || "item").replace(/[^a-zA-Z0-9_-]/g, "-");
    const kind = String(warning.kind || "distribution");
    const badgeLbl = String(
      warning.badge_label ||
        (kind === "reverse_split" ? "Reverse Split Check" : "Distribution Lag Check")
    );
    const sym = String(warning.ticker || "");
    const title = String(
      warning.title || `Unadjusted Corporate Action Check (${sym || "Fund"})`
    );
    const desc = String(warning.description || "");
    return `
      <span class="corporate-action-inline-wrap">
        <span class="corporate-action-badge">${escapeHtml(badgeLbl)}</span>
        <button
          type="button"
          class="info-popover-btn"
          data-corporate-action-popover="${escapeHtml(kind)}"
          popovertarget="${escapeHtml(safeId)}"
          aria-label="Corporate-action adjustment check details for ${escapeHtml(sym || "fund")}"
        >ⓘ</button>
        <div
          id="${escapeHtml(safeId)}"
          popover="auto"
          class="eb-popover"
          aria-label="Corporate-action adjustment check details"
        >
          <strong>${escapeHtml(title)}</strong>
          <p style="margin:0.35rem 0 0;">${escapeHtml(desc)}</p>
        </div>
      </span>
    `;
  }

  function renderTradeHighlightsHtml(activeData, state = WC.state.payload) {
    const highlights = (activeData.trade_highlights || []).filter((h) =>
      Boolean(h && h.signal_changed_today)
    );
    const badge = activeData.sample_basis_badge || {};
    const asOfDate =
      (highlights[0] && highlights[0].as_of_date) || badge.end_date || "latest session";
    const fresh =
      state?.market_price_freshness ||
      state?.widgets?.portfolio_vs_alternatives?.market_price_freshness ||
      state?.widgets?.sync_and_polling_status?.market_price_freshness ||
      WC.state.payload?.market_price_freshness ||
      null;
    const eodScheduleLabel = String(fresh?.eod_schedule_label || "").trim();
    const eodScheduleInlineHtml = eodScheduleLabel
      ? `<span class="field-hint" data-trade-highlights-eod-schedule="true">· ${escapeHtml(
          eodScheduleLabel
        )}</span>`
      : "";

    const popoverHtml = `
      <button
        type="button"
        class="info-popover-btn"
        popovertarget="trade-highlights-popover"
        aria-label="How Today's Trade Highlights work"
      >ⓘ</button>
      <div id="trade-highlights-popover" popover="auto" class="eb-popover" aria-label="Today's Trade Highlights explanation">
        <strong>Today's Trade Highlights</strong>
        <p style="margin:0.35rem 0 0;">
          Shows only portfolio sleeves whose trend rule (50/200-Day Moving Average, Single Moving Average (SMA), or Multi-Moving Average (MMA)) changed target exposure on the most recent end-of-day bar. Signal shifts execute on the next trading day's open (t + 1) in model backtests.
        </p>
      </div>
    `;

    if (highlights.length === 0) {
      return `
        <div class="trade-highlights-strip" id="portfolio-trade-highlights">
          <strong>Today's Trade Highlights:</strong>
          <span class="field-hint">No trend-rule exposure changes on the latest trading bar (${escapeHtml(asOfDate)}).</span>
          ${eodScheduleInlineHtml}
          ${popoverHtml}
        </div>
      `;
    }

    const chipsHtml = highlights
      .map((h, idx) => {
        const isBuy = String(h.action || "").toUpperCase() === "BUY";
        const chipCls = isBuy ? "is-buy" : "is-sell";
        const signalLabel = isBuy ? "Signal Buy" : "Signal Sell";
        const deltaExp = Number(h.delta_exposure_pct || 0);
        const deltaSign = deltaExp > 0 ? "+" : "";
        const wsHtml = renderWashSaleBadgeAndPopoverHtml(
          h.wash_sale_flag,
          `hl-${h.ticker}-${idx}`
        );
        const caHtml = renderCorporateActionBadgeAndPopoverHtml(
          h.corporate_action_warning,
          `hl-${h.ticker}-${idx}`
        );
        return `
          <span class="trade-highlight-chip ${chipCls}" data-trade-highlight-ticker="${escapeHtml(h.ticker)}">
            ${signalLabel} · ${escapeHtml(h.ticker)} · ${escapeHtml(h.trend_rule)} ${Number(
          h.prev_signal_pct || 0
        ).toFixed(0)}% → ${Number(h.latest_signal_pct || 0).toFixed(0)}% (${deltaSign}${deltaExp.toFixed(
          0
        )}% · Target ${fmtCurrency(h.signal_target_dollars)})
          </span>${wsHtml}${caHtml}
        `;
      })
      .join("");

    return `
      <div class="trade-highlights-strip" id="portfolio-trade-highlights">
        <strong>Today's Trade Highlights (${escapeHtml(asOfDate)}):</strong>
        ${chipsHtml}
        ${eodScheduleInlineHtml}
        ${popoverHtml}
      </div>
    `;
  }

  function renderMultiPortfolioComparisonHtml(trackedList, activePid) {
    if (!Array.isArray(trackedList) || trackedList.length <= 1) return "";
    const rowsHtml = trackedList
      .map((p) => {
        const pid = String(p.id || "");
        const isAct = pid === String(activePid);
        const hasDay = p.today_change_dollars !== null && p.today_change_dollars !== undefined;
        const dayChg = hasDay ? Number(p.today_change_dollars) : 0;
        const dayPct =
          p.today_change_pct !== null && p.today_change_pct !== undefined
            ? Number(p.today_change_pct)
            : 0;
        const unr = Number(p.total_unrealized_gain || 0);
        const unrPct = Number(p.total_unrealized_gain_pct || 0);
        const alertsCount = Number(p.trade_highlights_count || 0);
        const acctsCount = Array.isArray(p.account_ids) ? p.account_ids.length : 0;
        const dayCellHtml = hasDay
          ? `<td class="num-col ${dayChg >= 0 ? "text-green" : "text-red"}">${fmtSignedCurrency(
              dayChg
            )} (${P.formatSignedPctInline(dayPct, 2)})</td>`
          : `<td class="num-col field-hint">—</td>`;
        const cagrCls = P.cagrTextClass(p.cagr);
        const cagrCellHtml =
          p.cagr === null || p.cagr === undefined
            ? `<td class="num-col field-hint">—</td>`
            : `<td class="num-col${cagrCls ? " " + cagrCls : ""}">${fmtPct(p.cagr, 1)}</td>`;
        const volCellHtml =
          p.volatility_sigma === null || p.volatility_sigma === undefined
            ? `<td class="num-col field-hint">—</td>`
            : `<td class="num-col">${fmtPct(p.volatility_sigma, 1)}</td>`;
        const ddCellHtml =
          p.max_drawdown === null || p.max_drawdown === undefined
            ? `<td class="num-col field-hint">—</td>`
            : `<td class="num-col text-red">${fmtPct(p.max_drawdown, 1)}</td>`;
        const sharpeCellHtml =
          p.sharpe_ratio === null || p.sharpe_ratio === undefined
            ? `<td class="num-col field-hint">—</td>`
            : `<td class="num-col">${Number(p.sharpe_ratio).toFixed(2)}</td>`;
        const sortinoCellHtml =
          p.sortino_ratio === null || p.sortino_ratio === undefined
            ? `<td class="num-col field-hint">—</td>`
            : `<td class="num-col">${Number(p.sortino_ratio).toFixed(2)}</td>`;
        const timCellHtml =
          p.time_in_market === null || p.time_in_market === undefined
            ? `<td class="num-col field-hint">—</td>`
            : `<td class="num-col">${fmtPct(p.time_in_market, 1)}</td>`;
        return `
          <tr class="${isAct ? "is-active-row" : ""}" data-comparison-portfolio-id="${escapeHtml(pid)}">
            <th scope="row">
              <button
                type="button"
                class="acct-name-link-btn"
                data-select-portfolio-id="${escapeHtml(pid)}"
              >${escapeHtml(p.name || pid)}</button>
              ${p.is_primary ? ' <span class="badge-muted">Primary</span>' : ""}
            </th>
            <td class="num-col">${acctsCount}</td>
            <td class="num-col"><strong>${fmtCurrency(p.liquid_balance ?? 0)}</strong></td>
            ${dayCellHtml}
            <td class="num-col ${unr >= 0 ? "text-green" : "text-red"}">${fmtSignedCurrency(
          unr
        )} (${P.formatSignedPctInline(unrPct, 1)})</td>
            <td>${escapeHtml(p.trend_rule || "Buy & Hold")}</td>
            ${cagrCellHtml}
            ${volCellHtml}
            ${ddCellHtml}
            ${sharpeCellHtml}
            ${sortinoCellHtml}
            ${timCellHtml}
            <td class="num-col">${
          alertsCount > 0
            ? `<span class="badge-amber">${alertsCount} alert${alertsCount === 1 ? "" : "s"}</span>`
            : `<span class="field-hint">0</span>`
        }</td>
            <td class="row-actions">
              <button
                type="button"
                class="btn btn-sm"
                data-edit-portfolio-id="${escapeHtml(pid)}"
              >Edit</button>
            </td>
          </tr>
        `;
      })
      .join("");

    return `
      <div class="sub-card-section" id="portfolio-comparison-section">
        <div class="sub-card-head">
          <div>
            <div class="field-label-row">
              <h3>Tracked Portfolios Side-by-Side (${trackedList.length})</h3>
              <button
                type="button"
                class="info-popover-btn"
                id="btn-tracked-portfolios-info"
                popovertarget="tracked-portfolios-comparison-popover"
                aria-label="How tracked portfolios side-by-side metrics are calculated"
              >ⓘ</button>
              <div
                id="tracked-portfolios-comparison-popover"
                popover="auto"
                class="eb-popover"
                aria-label="Tracked portfolios side-by-side comparison details"
              >
                <strong>Tracked Portfolios Side-by-Side</strong>
                <p style="margin:0.35rem 0 0;">
                  <strong>Live Register Columns:</strong> <code>Accounts</code>, <code>Liquid Balance</code>, <code>Today's ±</code>, and <code>Unrealized ±</code> sum the actual cash and open share lots in the investment accounts assigned to each portfolio.
                </p>
                <p style="margin:0.35rem 0 0;">
                  <strong>Strategy Backtest Columns:</strong> <code>Annual Return (CAGR)</code>, <code>Volatility σ</code>, <code>Worst Drop</code>, <code>Sharpe</code>, <code>Sortino</code>, and <code>Time Invested</code> come from each portfolio's target sleeve strategy backtested over its common daily price overlap (windows under 1 year show cumulative period return; 1+ years show annualized CAGR, which differs from open-lot <code>Unrealized ±</code>).
                </p>
              </div>
            </div>
            <p class="field-hint">Click any portfolio name to view it, or click <strong>Edit</strong> to rename a portfolio or choose which investment accounts it includes.</p>
          </div>
        </div>
        <div tabindex="0" role="region" aria-label="Tracked portfolios side-by-side comparison" class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Portfolio</th>
                <th class="num-col">Accounts</th>
                <th class="num-col">Liquid Balance</th>
                <th class="num-col">Today's ±</th>
                <th class="num-col">Unrealized ±</th>
                <th>Trend Rule</th>
                <th class="num-col">Annual Return (CAGR)</th>
                <th class="num-col">Volatility σ</th>
                <th class="num-col">Worst Drop</th>
                <th class="num-col">Sharpe</th>
                <th class="num-col">Sortino</th>
                <th class="num-col">Time Invested</th>
                <th class="num-col">Trade Alerts</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </div>
    `;
  }

  function renderColdBootSyncCardHtml() {
    return `
      <div class="actual-returns-empty-state" id="portfolios-initial-sync-card" role="region" aria-labelledby="portfolios-initial-sync-heading">
        <h3 id="portfolios-initial-sync-heading" style="margin:0 0 0.35rem;">Download Closing Market Prices to Run Strategy Backtests</h3>
        <p class="field-hint" style="margin:0;">
          Ebenezer Money ships without pre-bundled stock or ETF price history. Perform a one-time sync to download daily closing prices for core reference ETFs and yields (<code>SPY</code>, <code>AGG</code>, <code>VTI</code>, <code>VXUS</code>, <code>BND</code>, <code>TLT</code>, <code>IAU</code>, <code>BIL</code>, <code>QQQ</code>, <code>^IRX</code>, <code>^TNX</code>) plus any tickers held in your registers so historical returns, drawdowns, and trend signals can be calculated locally.
        </p>
        <div class="button-row" style="margin-top:0.65rem;">
          <button type="button" class="btn btn-primary" data-action="trigger-initial-eod-sync">Download closing prices</button>
        </div>
      </div>
    `;
  }

  function renderMarketAndHoldingsSectionHtml(state, activeData, trackedList, requiresInitialSync) {
    return `
      <div class="sub-card-section" style="border-top:0;padding-top:0;margin-top:0;">
        <div class="sub-card-head">
          <h3>Market &amp; Holdings Today</h3>
        </div>
        ${renderPriceFreshnessBarHtml(state)}
        ${renderHoldingsHeadlineHtml(state, activeData, trackedList)}
        ${renderMarketStripHtml(state)}
        ${requiresInitialSync ? "" : renderTradeHighlightsHtml(activeData, state)}
      </div>
    `;
  }

  function renderPositionsSectionHtml(state, activePid, activeData, activeMeta, activeName) {
    const allPositions = state?.widgets?.net_worth_buckets?.positions || [];
    const accounts = state?.widgets?.account_registers?.accounts || [];
    const activeAcctIds = new Set(
      (
        activeData.account_ids ||
        activeMeta.account_ids ||
        accounts
          .filter(
            (a) =>
              WC.domain.INVESTMENT_ACCOUNT_TYPES.has(String(a.account_type || "")) &&
              String(a.portfolio_id || "primary") === activePid
          )
          .map((a) => a.id)
      ).map((id) => Number(id))
    );
    const scopedPositions =
      Array.isArray(activeData.positions) && activeData.positions.length > 0
        ? activeData.positions
        : allPositions.filter(
            (p) =>
              activeAcctIds.has(Number(p.account_id)) ||
              String(p.portfolio_id || "primary") === activePid
          );

    const scopedAcctIdSet = new Set(scopedPositions.map((p) => Number(p.account_id)));
    const invAccounts = accounts.filter(
      (a) => activeAcctIds.has(Number(a.id)) || scopedAcctIdSet.has(Number(a.id))
    );
    if (
      S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER !== "all" &&
      !invAccounts.some((a) => String(a.id) === String(S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER))
    ) {
      S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER = "all";
    }
    const filteredPositions =
      S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER === "all"
        ? scopedPositions
        : scopedPositions.filter(
            (p) => String(p.account_id) === String(S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER)
          );
    const totalPositionsVal = filteredPositions.reduce(
      (acc, p) => acc + Number(p.market_value || 0),
      0
    );

    const posFilterOptions = [
      `<option value="all" ${
        S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER === "all" ? "selected" : ""
      }>All accounts (${scopedPositions.length})</option>`,
    ]
      .concat(
        invAccounts.map(
          (a) =>
            `<option value="${a.id}" ${
              String(a.id) === String(S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER) ? "selected" : ""
            }>${escapeHtml(a.name)}</option>`
        )
      )
      .join("");

    const wsExposure = activeData?.wash_sale_exposure || {};
    const posFlagsByKey = wsExposure.position_flags_by_key || {};
    const coolingWindows = Array.isArray(wsExposure.active_cooling_off_windows)
      ? wsExposure.active_cooling_off_windows
      : [];
    const coolingBannerHtml =
      coolingWindows.length > 0
        ? `
          <div class="wash-sale-cooling-banner" id="portfolio-wash-sale-cooling-banner" role="status">
            <div class="field-label-row">
              <strong>Active 30-Day Post-Loss Windows (${coolingWindows.length}):</strong>
              <button
                type="button"
                class="info-popover-btn"
                id="btn-wash-sale-cooling-info"
                popovertarget="wash-sale-cooling-popover"
                aria-label="How 30-day post-loss wash-sale windows work"
              >ⓘ</button>
              <div
                id="wash-sale-cooling-popover"
                popover="auto"
                class="eb-popover"
                aria-label="30-day post-loss wash-sale window details"
              >
                <strong>IRS §1091 30-Day Post-Loss Window</strong>
                <p style="margin:0.35rem 0 0;">
                  Under IRS §1091, buying back the same or a substantially identical security in any household account (including a Traditional IRA, Roth IRA, or HSA) within 30 calendar days before or after realizing a taxable loss disallows the loss deduction (and permanently loses it if repurchased inside an IRA or Roth).
                </p>
              </div>
            </div>
            ${coolingWindows
              .map((w) => `<div>${escapeHtml(w.description || "")}</div>`)
              .join("")}
          </div>
        `
        : "";

    const posRowsHtml =
      filteredPositions.length > 0
        ? filteredPositions
            .map((p, idx) => {
              const hasDay = p.day_change_dollars !== null && p.day_change_dollars !== undefined;
              const dayChg = hasDay ? Number(p.day_change_dollars) : 0;
              const dayPct =
                p.day_change_pct !== null && p.day_change_pct !== undefined
                  ? Number(p.day_change_pct)
                  : 0;
              const unr = Number(p.unrealized_gain || 0);
              const unrPct = Number(p.unrealized_gain_pct || 0);
              const pKey = `${p.account_id}:${String(p.ticker || "").trim().toUpperCase()}`;
              const posWsFlag = p.wash_sale_flag || posFlagsByKey[pKey] || null;
              const posWsHtml = posWsFlag
                ? ` ${renderWashSaleBadgeAndPopoverHtml(posWsFlag, `pos-${p.account_id}-${p.ticker}-${idx}`)}`
                : "";
              const dayCellHtml = hasDay
                ? `<td class="num-col ${dayChg >= 0 ? "text-green" : "text-red"}">${fmtSignedCurrency(
                    dayChg
                  )} (${P.formatSignedPctInline(dayPct, 2)})</td>`
                : `<td class="num-col field-hint">—</td>`;
              return `
                <tr>
                  <th scope="row">${escapeHtml(p.account_name || "")}</th>
                  <td>${escapeHtml(P.ownerLabelFor(p.owner))}</td>
                  <td><strong>${escapeHtml(p.ticker)}</strong>${posWsHtml}</td>
                  <td>${escapeHtml(P.formatAssetClassLabel(p.asset_class))}</td>
                  <td class="num-col">${fmtShares(p.shares)}</td>
                  <td class="num-col">${fmtCurrencyExact(p.avg_cost_per_share)}</td>
                  <td class="num-col">${fmtCurrency(p.cost_basis_total)}</td>
                  <td class="num-col">${fmtCurrencyExact(p.live_price)}</td>
                  ${dayCellHtml}
                  <td class="num-col"><strong>${fmtCurrency(p.market_value)}</strong></td>
                  <td class="num-col ${unr >= 0 ? "text-green" : "text-red"}">${fmtSignedCurrency(
                unr
              )} (${P.formatSignedPctInline(unrPct, 1)})</td>
                </tr>
              `;
            })
            .join("")
        : activeAcctIds.size === 0
          ? `<tr><td colspan="11">No investment accounts are assigned to ${escapeHtml(
              activeName
            )} yet. Click <strong>Edit</strong> above to assign investment accounts to ${escapeHtml(
              activeName
            )}, or record share holdings on the <strong>Accounts</strong> tab.</td></tr>`
          : `<tr><td colspan="11">No security positions recorded in ${escapeHtml(
              activeName
            )} yet. Record share buys or statement share counts on the Accounts tab.</td></tr>`;

    return `
      <div class="sub-card-section">
        <div class="sub-card-head">
          <div>
            <h3>Current Investment Positions (${filteredPositions.length}) — Market Value ${fmtCurrency(
      totalPositionsVal
    )}</h3>
            <p class="field-hint">Read-only share holdings scoped to ${escapeHtml(
              activeName
            )}. Enter buys, sells, or statement adjustments on the Accounts tab.</p>
          </div>
          <div class="register-filter-controls">
            <label for="portfolio-positions-account-filter" class="field-hint">Account:</label>
            <select id="portfolio-positions-account-filter" data-action="filter-portfolio-positions">${posFilterOptions}</select>
            <button type="button" class="btn btn-sm" id="btn-export-positions-csv">Export positions (.csv)</button>
          </div>
        </div>
        ${coolingBannerHtml}
        <div tabindex="0" role="region" aria-label="Current investment positions" class="table-wrapper">
          <table class="data-table">
            <thead>
              <tr>
                <th>Account</th>
                <th>Owner</th>
                <th>Ticker</th>
                <th>Class</th>
                <th class="num-col">Shares</th>
                <th class="num-col">Avg Cost</th>
                <th class="num-col">Cost Basis</th>
                <th class="num-col">Price</th>
                <th class="num-col">Today's ±</th>
                <th class="num-col">Market Value</th>
                <th class="num-col">Unrealized ±</th>
              </tr>
            </thead>
            <tbody>${posRowsHtml}</tbody>
          </table>
        </div>
      </div>
    `;
  }

  async function exportPositionsCsv() {
    const pid = P.resolveActivePortfolioId(WC.state.payload);
    const params = new URLSearchParams();
    if (pid) params.set("portfolio_id", pid);
    if (
      S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER &&
      S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER !== "all"
    ) {
      params.set("account_id", String(S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER));
    }
    const qs = params.toString();
    await withGlobalBusy("Exporting positions CSV…", async () => {
      await WC.api.downloadCsv(
        `/api/export/positions.csv${qs ? "?" + qs : ""}`,
        "ebenezer_positions.csv"
      );
    });
    showNotice("Exported positions CSV.", false);
  }

  Object.assign(P, {
    buildSparklineSvg,
    renderPriceFreshnessBarHtml,
    renderMarketStripHtml,
    renderHoldingsHeadlineHtml,
    renderWashSaleBadgeAndPopoverHtml,
    renderCorporateActionBadgeAndPopoverHtml,
    renderTradeHighlightsHtml,
    renderMultiPortfolioComparisonHtml,
    renderColdBootSyncCardHtml,
    renderMarketAndHoldingsSectionHtml,
    renderPositionsSectionHtml,
    exportPositionsCsv,
  });
})();
