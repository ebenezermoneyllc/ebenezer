/**
 * Ebenezer Money Reports Tab (`tab_reports.js`)
 *
 * Generic declarative renderer for built-in reports (`ebenezer/reports/builtin/`).
 *
 * Zero financial math in JavaScript; zero raw hex or hardcoded rgba literals;
 * zero static min/max/minlength/maxlength attributes; zero tooltip title attributes.
 */
(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before tab_reports.js");
  }

  const {
    currencyExact: fmtCurrencyExact,
    signedCurrencyExact: fmtSignedCurrencyExact,
    pct: fmtPct,
    escapeHtml,
    escapePlotlyText,
  } = WC.fmt;
  const {
    showNotice,
    withGlobalBusy,
    runUiAsync,
    initPopovers,
    closeOpenPopovers,
  } = WC.ui;

  const TEXT_COLLATOR = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

  const CHART_TYPE_LABELS = {
    grouped_bar: "Grouped Bar",
    stacked_bar: "Stacked Bar",
    bar: "Bar",
    line: "Line",
    pie: "Pie",
  };

  let CATALOG_LOADED = false;
  let CATALOG_INFLIGHT = null;
  let CATALOG_DATA = {
    reports: [],
    hidden_reports: [],
    accounts: [],
  };
  let SELECTED_REPORT_ID = "";
  let ACTIVE_FILTERS = {};
  let ACTIVE_DISPLAY_MODE = "table";
  let ACTIVE_CHART_TYPE = "grouped_bar";
  let ACTIVE_RESULT = null;
  let REPORT_ERROR = "";
  let IS_RUNNING = false;
  let RUN_SEQ = 0;
  let SORT_KEY = "";
  let SORT_DIR = "desc";
  let HIDDEN_ACCORDION_OPEN = false;
  let SHOW_HIDDEN_ACCOUNTS_BY_KEY = {};

  function isReadOnlyMode() {
    return Boolean(
      (typeof WC.isStaticDemo === "function" && WC.isStaticDemo()) ||
        WC.state.runtimeConfig?.mode === "snapshot"
    );
  }

  function reportIdFromHash() {
    if (typeof window === "undefined") return "";
    const clean = String(window.location.hash || "")
      .replace(/^#\/?/, "")
      .split("?")[0]
      .trim()
      .replace(/\/+$/, "");
    if (!/^reports\/.+/i.test(clean)) return "";
    const rawId = clean.slice("reports/".length).trim();
    if (!rawId || rawId.includes("/")) return "";
    try {
      return decodeURIComponent(rawId).trim().toLowerCase();
    } catch (_) {
      return "";
    }
  }

  function getVisibleReports() {
    return Array.isArray(CATALOG_DATA.reports) ? CATALOG_DATA.reports : [];
  }

  function getHiddenReports() {
    return Array.isArray(CATALOG_DATA.hidden_reports) ? CATALOG_DATA.hidden_reports : [];
  }

  function getSelectedReport() {
    const visible = getVisibleReports();
    return visible.find((r) => String(r.report_id) === SELECTED_REPORT_ID) || visible[0] || null;
  }

  function getCatalogAccounts() {
    if (Array.isArray(CATALOG_DATA.accounts) && CATALOG_DATA.accounts.length > 0) {
      return CATALOG_DATA.accounts;
    }
    return WC.state.payload?.widgets?.account_registers?.accounts || [];
  }

  function getEligibleAccountsForFilter(filterSpec) {
    const all = getCatalogAccounts();
    const allowedTypes = Array.isArray(filterSpec?.allowed_account_types)
      ? new Set(filterSpec.allowed_account_types.map((t) => String(t).toLowerCase()))
      : null;
    const includeClosed = filterSpec?.include_closed_accounts !== false;
    return all.filter((a) => {
      if (!a) return false;
      if (!includeClosed && Boolean(a.is_closed)) return false;
      if (allowedTypes && allowedTypes.size > 0) {
        return allowedTypes.has(String(a.account_type || "").toLowerCase());
      }
      return true;
    });
  }

  function getVisibleAccountsForFilter(filterSpec, selectedIds) {
    const eligible = getEligibleAccountsForFilter(filterSpec);
    const closedEligible = eligible.filter((a) => Boolean(a.is_closed));
    const selSet = new Set((Array.isArray(selectedIds) ? selectedIds : []).map(Number));
    const fKey = String(filterSpec?.key || "");
    const hasSelectedClosed = closedEligible.some((a) => selSet.has(Number(a.id)));
    const showHidden = Boolean(SHOW_HIDDEN_ACCOUNTS_BY_KEY[fKey]) || hasSelectedClosed;
    const visible = showHidden ? eligible : eligible.filter((a) => !a.is_closed);
    return {
      eligible,
      visible,
      closedCount: closedEligible.length,
      showHidden,
    };
  }

  function buildAccountChecklistHtml(filterSpec, selectedIds) {
    const key = String(filterSpec?.key || "");
    const selSet = new Set((Array.isArray(selectedIds) ? selectedIds : []).map(Number));
    const { visible, closedCount } = getVisibleAccountsForFilter(filterSpec, selectedIds);
    if (visible.length === 0) {
      if (closedCount > 0) {
        return `<p class="field-hint">All ${closedCount} eligible accounts are hidden. Check &ldquo;Show hidden accounts&rdquo; above to select them.</p>`;
      }
      return `<p class="field-hint">No eligible accounts available.</p>`;
    }
    return visible
      .map((a) => {
        const aid = Number(a.id);
        const checked = selSet.has(aid);
        const tLbl = WC.domain?.acctTypeLabel
          ? WC.domain.acctTypeLabel(a.account_type)
          : String(a.account_type || "");
        const closedBadge = a.is_closed ? ' <span class="badge-muted">Closed</span>' : "";
        const closedTxt = a.is_closed ? " (Closed)" : "";
        return `
          <label class="checkbox-row reports-account-check-row">
            <input type="checkbox" data-report-account-id="${aid}" data-account-filter-key="${escapeHtml(key)}" ${
          checked ? "checked" : ""
        } aria-label="${escapeHtml(`${a.name} (${tLbl})${closedTxt}`)}">
            <span>${escapeHtml(a.name)} <span class="field-hint">${escapeHtml(tLbl)}</span>${closedBadge}</span>
          </label>`;
      })
      .join("");
  }

  function buildInitialFiltersForReport(report, { ignoreSaved = false } = {}) {
    const next = {};
    SHOW_HIDDEN_ACCOUNTS_BY_KEY = {};
    if (!report) return next;
    const saved = !ignoreSaved && report.saved_filters && typeof report.saved_filters === "object"
      ? report.saved_filters
      : {};
    const filters = Array.isArray(report.filters) ? report.filters : [];

    filters.forEach((f) => {
      const k = String(f.key || "");
      if (!k) return;
      if (Object.prototype.hasOwnProperty.call(saved, k) && saved[k] !== undefined) {
        const savedVal = Array.isArray(saved[k]) ? saved[k].slice() : saved[k];
        next[k] = savedVal;
        if (f.filter_type === "account_multi" && Array.isArray(savedVal)) {
          const savedSet = new Set(savedVal.map(Number));
          const hasClosed = getEligibleAccountsForFilter(f).some(
            (a) => Boolean(a.is_closed) && savedSet.has(Number(a.id))
          );
          if (hasClosed) SHOW_HIDDEN_ACCOUNTS_BY_KEY[k] = true;
        }
        return;
      }
      if (f.filter_type === "account_multi") {
        const eligible = getEligibleAccountsForFilter(f);
        const activeEligible = eligible.filter((a) => !a.is_closed);
        if (Array.isArray(f.default) && f.default.length > 0) {
          next[k] = f.default.map((id) => Number(id)).filter((id) => Number.isFinite(id));
          const defSet = new Set(next[k]);
          if (eligible.some((a) => Boolean(a.is_closed) && defSet.has(Number(a.id)))) {
            SHOW_HIDDEN_ACCOUNTS_BY_KEY[k] = true;
          }
        } else if (Array.isArray(f.default_account_types) && f.default_account_types.length > 0) {
          const defTypes = new Set(f.default_account_types.map((t) => String(t).toLowerCase()));
          next[k] = activeEligible
            .filter((a) => defTypes.has(String(a.account_type || "").toLowerCase()))
            .map((a) => Number(a.id));
        } else {
          next[k] = activeEligible.map((a) => Number(a.id));
        }
        return;
      }
      if (f.filter_type === "boolean") {
        next[k] = Boolean(f.default);
        return;
      }
      next[k] = f.default !== undefined && f.default !== null ? f.default : "";
    });

    if (Object.prototype.hasOwnProperty.call(next, "calendar_year")) {
      const yrStr = String(next.calendar_year || "").trim();
      if (/^\d{4}$/.test(yrStr)) {
        if (Object.prototype.hasOwnProperty.call(next, "start_date") && !next.start_date) {
          next.start_date = `${yrStr}-01-01`;
        }
        if (Object.prototype.hasOwnProperty.call(next, "end_date") && !next.end_date) {
          next.end_date = `${yrStr}-12-31`;
        }
      }
    }
    return next;
  }

  function applyReportSelectionState(report, { resetFilters = true } = {}) {
    if (!report) {
      SELECTED_REPORT_ID = "";
      ACTIVE_FILTERS = {};
      ACTIVE_RESULT = null;
      return;
    }
    SELECTED_REPORT_ID = String(report.report_id);
    if (resetFilters) {
      ACTIVE_FILTERS = buildInitialFiltersForReport(report, { ignoreSaved: false });
      ACTIVE_DISPLAY_MODE = String(report.default_display_mode || "table");
      const allowedCharts = Array.isArray(report.allowed_chart_types) && report.allowed_chart_types.length > 0
        ? report.allowed_chart_types
        : ["grouped_bar"];
      const defChart = String(report.default_chart_type || allowedCharts[0] || "grouped_bar");
      ACTIVE_CHART_TYPE = allowedCharts.includes(defChart) ? defChart : String(allowedCharts[0]);
      SORT_KEY = "";
      SORT_DIR = "desc";
    }
  }

  function resolveChartSeriesColor(seriesSpec, idx) {
    const cfg = WC.viz();
    const grp = String(seriesSpec?.viz_group || "").trim();
    const tok = String(seriesSpec?.viz_token || "").trim();
    if (grp && tok) {
      const map = cfg[grp];
      if (Array.isArray(map)) {
        const m = /^slot_(\d+)$/.exec(tok);
        if (m && map[Number(m[1]) - 1]) return map[Number(m[1]) - 1];
      } else if (map && typeof map === "object" && map[tok]) {
        return map[tok];
      }
    }
    const slots = Array.isArray(cfg.strategy_slots) ? cfg.strategy_slots : [];
    if (slots.length > 0) return slots[idx % slots.length];
    return cfg.semantic?.accent || "";
  }

  function formatChartValuePrefixSuffix(yFormat) {
    if (yFormat === "currency") return { tickprefix: "$", ticksuffix: "", hoverFmt: "$%{y:,.2f}" };
    if (yFormat === "percent") return { tickprefix: "", ticksuffix: "%", hoverFmt: "%{y:.1f}%" };
    return { tickprefix: "", ticksuffix: "", hoverFmt: "%{y:,.2f}" };
  }

  function mountCharts() {
    if (ACTIVE_DISPLAY_MODE === "table" || isReadOnlyMode()) return;
    const panel = document.getElementById("reports-panel");
    if (!panel || panel.hidden) return;
    const charts = Array.isArray(ACTIVE_RESULT?.charts) ? ACTIVE_RESULT.charts : [];
    if (charts.length === 0) return;
    if (!window.Plotly || typeof window.Plotly.react !== "function") return;

    const cfg = WC.viz();
    const sem = cfg.semantic || {};
    const coneCfg = cfg.wealth_cone || {};
    const chartCfg = cfg.charts || {};
    const barAlpha = Number(chartCfg.bar_alpha ?? 0.82);
    const compactBp = Number(chartCfg.compact_breakpoint_px || 520);

    charts.forEach((chartSpec, cIdx) => {
      const hostEl = document.getElementById(`report-plotly-host-${cIdx}`);
      if (!hostEl) return;
      const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < compactBp;
      const tickSize = isCompact
        ? Number(chartCfg.font_size_compact || 10)
        : Number(chartCfg.font_size_desktop || 11);
      const legendSize = isCompact
        ? Number(chartCfg.legend_font_size_compact || 9.5)
        : Number(chartCfg.legend_font_size_desktop || 11);

      const chartType = String(ACTIVE_CHART_TYPE || chartSpec.chart_type || "grouped_bar");
      const xKey = String(chartSpec.x_key || "label");
      const dataRows = Array.isArray(chartSpec.data_rows) ? chartSpec.data_rows : [];
      const seriesList = Array.isArray(chartSpec.series) ? chartSpec.series : [];
      const xVals = dataRows.map((r) => String(r?.[xKey] ?? ""));
      const { tickprefix, ticksuffix, hoverFmt } = formatChartValuePrefixSuffix(chartSpec.y_format);

      let traces = [];
      if (chartType === "pie") {
        const primarySeries = seriesList[0] || null;
        const sKey = primarySeries ? String(primarySeries.key) : "";
        const pieVals = dataRows.map((r) => Math.max(0, Math.abs(Number(r?.[sKey] ?? 0))));
        const pieColors = dataRows.map((_r, rIdx) => resolveChartSeriesColor(seriesList[rIdx % Math.max(1, seriesList.length)], rIdx));
        traces = [
          {
            type: "pie",
            labels: xVals.map((v) => escapePlotlyText(v)),
            values: pieVals,
            marker: { colors: pieColors },
            textinfo: "label+percent",
            hovertemplate: primarySeries
              ? `%{label}: ${hoverFmt.replace("%{y", "%{value")}<extra>${escapePlotlyText(primarySeries.label || "")}</extra>`
              : "%{label}: %{value}<extra></extra>",
          },
        ];
      } else {
        traces = seriesList.map((s, sIdx) => {
          const sKey = String(s.key || "");
          const baseColor = resolveChartSeriesColor(s, sIdx);
          const yVals = dataRows.map((r) => {
            const raw = r?.[sKey];
            return raw === null || raw === undefined ? 0 : Number(raw);
          });
          if (chartType === "line") {
            return {
              type: "scatter",
              mode: "lines+markers",
              name: escapePlotlyText(s.label || sKey),
              x: xVals,
              y: yVals,
              line: { color: baseColor, width: Number(chartCfg.primary_line_width || 2.8) },
              marker: { color: baseColor, size: 6 },
              hovertemplate: `${escapePlotlyText(s.label || sKey)}: ${hoverFmt}<extra></extra>`,
            };
          }
          let markerColor = baseColor;
          try {
            markerColor = WC.rgba(baseColor, barAlpha);
          } catch (_) {
            markerColor = baseColor;
          }
          return {
            type: "bar",
            name: escapePlotlyText(s.label || sKey),
            x: xVals,
            y: yVals,
            marker: { color: markerColor },
            hovertemplate: `${escapePlotlyText(s.label || sKey)}: ${hoverFmt}<extra></extra>`,
          };
        });
      }

      const layout = {
        barmode: chartType === "stacked_bar" ? "stack" : "group",
        margin: isCompact ? { l: 52, r: 12, t: 44, b: 48 } : { l: 68, r: 18, t: 36, b: 48 },
        height: isCompact ? 310 : 350,
        paper_bgcolor: coneCfg.paper_bgcolor,
        plot_bgcolor: coneCfg.plot_bgcolor,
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
      };

      if (chartType !== "pie") {
        layout.xaxis = {
          type: "category",
          title: chartSpec.x_title ? { text: escapePlotlyText(chartSpec.x_title) } : undefined,
          gridcolor: coneCfg.grid_subtle || coneCfg.grid_color,
          tickfont: { size: tickSize, color: coneCfg.axis_text_color },
        };
        layout.yaxis = {
          type: "linear",
          title: chartSpec.y_title ? { text: escapePlotlyText(chartSpec.y_title) } : undefined,
          tickprefix,
          ticksuffix,
          separatethousands: true,
          gridcolor: coneCfg.grid_color,
          zeroline: true,
          zerolinecolor: coneCfg.zero_line_color,
          tickfont: { size: tickSize, color: coneCfg.axis_text_color },
        };
      }

      if (!hostEl._fullLayout) {
        hostEl.innerHTML = "";
      }
      window.Plotly.react(
        hostEl,
        traces,
        WC.charts.withBrandStamp(
          layout,
          chartType === "pie" ? { axisless: true } : { categoryAxis: true }
        ),
        {
          responsive: true,
          displayModeBar: false,
        }
      );
    });
  }

  function formatAccountMultiSummary(filterSpec, selectedIds) {
    const { visible, showHidden } = getVisibleAccountsForFilter(filterSpec, selectedIds);
    const selSet = new Set((Array.isArray(selectedIds) ? selectedIds : []).map(Number));
    const chosen = visible.filter((a) => selSet.has(Number(a.id)));
    if (chosen.length === 0) return "Accounts: None selected";
    if (chosen.length === 1) return `Account: ${chosen[0].name}`;
    if (chosen.length === visible.length) {
      return showHidden
        ? `Accounts: All eligible (${chosen.length})`
        : `Accounts: All active (${chosen.length})`;
    }
    return `Accounts: ${chosen.length} of ${visible.length} selected`;
  }

  function renderFilterControlHtml(f) {
    const key = String(f.key || "");
    const label = String(f.label || key);
    const fType = String(f.filter_type || "text");
    const val = ACTIVE_FILTERS[key];

    if (fType === "calendar_year" || fType === "select") {
      const opts = Array.isArray(f.options) ? f.options : [];
      const curStr = val === undefined || val === null ? "" : String(val);
      const optsHtml = opts
        .map((opt) => {
          const oVal = String(opt?.value ?? "");
          const oLbl = String(opt?.label ?? oVal);
          return `<option value="${escapeHtml(oVal)}" ${oVal === curStr ? "selected" : ""}>${escapeHtml(oLbl)}</option>`;
        })
        .join("");
      return `
        <div class="reports-filter-field">
          <label for="report-filter-${escapeHtml(key)}">${escapeHtml(label)}</label>
          <select id="report-filter-${escapeHtml(key)}" data-report-filter="${escapeHtml(key)}" data-filter-type="${escapeHtml(fType)}">
            ${optsHtml}
          </select>
        </div>`;
    }

    if (fType === "date") {
      const dateStr = val === undefined || val === null ? "" : String(val).slice(0, 10);
      return `
        <div class="reports-filter-field">
          <label for="report-filter-${escapeHtml(key)}">${escapeHtml(label)}</label>
          <input type="date" id="report-filter-${escapeHtml(key)}" data-report-filter="${escapeHtml(key)}" data-filter-type="date" value="${escapeHtml(dateStr)}">
        </div>`;
    }

    if (fType === "account_multi") {
      const selIds = Array.isArray(val) ? val.map(Number) : [];
      const { closedCount, showHidden } = getVisibleAccountsForFilter(f, selIds);
      const summaryLabel = formatAccountMultiSummary(f, selIds);
      const rowsHtml = buildAccountChecklistHtml(f, selIds);
      const showHiddenToggleHtml =
        closedCount > 0 && f.include_closed_accounts !== false
          ? `<div class="reports-accounts-popover-options">
              <label class="checkbox-row reports-show-hidden-accounts-row" for="report-show-hidden-accounts-${escapeHtml(
                key
              )}">
                <input type="checkbox" id="report-show-hidden-accounts-${escapeHtml(
                  key
                )}" data-report-show-hidden-accounts="${escapeHtml(key)}" ${showHidden ? "checked" : ""}>
                <span>Show hidden accounts (${closedCount})</span>
              </label>
            </div>`
          : "";
      return `
        <div class="reports-filter-field">
          <span class="register-filter-label">${escapeHtml(label)}</span>
          <button type="button" class="btn btn-sm" id="btn-report-accounts-toggle" popovertarget="reports-accounts-popover" aria-label="${escapeHtml(
            `${label}: ${summaryLabel}`
          )}">${escapeHtml(summaryLabel)} ▾</button>
          <div id="reports-accounts-popover" popover="auto" class="eb-popover reports-accounts-popover" aria-label="${escapeHtml(label)}">
            <strong>${escapeHtml(label)}</strong>
            <div class="button-row" style="margin-block:0.45rem;">
              <button type="button" class="btn btn-sm" id="btn-report-accounts-taxable">Taxable only</button>
              <button type="button" class="btn btn-sm" id="btn-report-accounts-all">All eligible</button>
              <button type="button" class="btn btn-sm btn-primary" id="btn-report-accounts-apply">Apply</button>
            </div>
            ${showHiddenToggleHtml}
            <div class="reports-accounts-checklist" data-account-checklist-key="${escapeHtml(key)}">${rowsHtml}</div>
          </div>
        </div>`;
    }

    if (fType === "boolean") {
      return `
        <div class="reports-filter-field reports-filter-checkbox-field">
          <label class="checkbox-row" for="report-filter-${escapeHtml(key)}">
            <input type="checkbox" id="report-filter-${escapeHtml(key)}" data-report-filter="${escapeHtml(key)}" data-filter-type="boolean" ${
        val ? "checked" : ""
      }>
            <span>${escapeHtml(label)}</span>
          </label>
        </div>`;
    }

    if (fType === "number") {
      const numStr = val === undefined || val === null ? "" : String(val);
      return `
        <div class="reports-filter-field">
          <label for="report-filter-${escapeHtml(key)}">${escapeHtml(label)}</label>
          <input type="number" step="any" id="report-filter-${escapeHtml(key)}" data-report-filter="${escapeHtml(key)}" data-filter-type="number" value="${escapeHtml(numStr)}">
        </div>`;
    }

    const textStr = val === undefined || val === null ? "" : String(val);
    return `
      <div class="reports-filter-field">
        <label for="report-filter-${escapeHtml(key)}">${escapeHtml(label)}</label>
        <input type="text" id="report-filter-${escapeHtml(key)}" data-report-filter="${escapeHtml(key)}" data-filter-type="text" data-bound="report_custom_text" value="${escapeHtml(
      textStr
    )}" placeholder="${escapeHtml(f.placeholder || "")}">
      </div>`;
  }

  function formatCellHtml(col, rawVal, row) {
    const colType = String(col.col_type || "text");
    const key = String(col.key || "");
    if (rawVal === null || rawVal === undefined || rawVal === "") {
      if (colType === "currency" || colType === "number" || colType === "percent") {
        if (key === "price_paid" || key === "gain_loss") {
          return `<span class="badge-amber">Missing Basis</span>`;
        }
        return `<span class="field-hint">—</span>`;
      }
      return `<span class="field-hint">—</span>`;
    }
    if (colType === "date") {
      return escapeHtml(String(rawVal).slice(0, 10));
    }
    if (colType === "currency") {
      const n = Number(rawVal);
      if (!Number.isFinite(n)) return `<span class="field-hint">—</span>`;
      if (key.includes("gain") || key === "net_cash_flow" || key.includes("delta")) {
        const cls = n > 0.004 ? "text-green" : n < -0.004 ? "text-red" : "";
        return `<span class="${cls}">${escapeHtml(fmtSignedCurrencyExact(n))}</span>`;
      }
      return escapeHtml(fmtCurrencyExact(n));
    }
    if (colType === "number") {
      const n = Number(rawVal);
      if (!Number.isFinite(n)) return `<span class="field-hint">—</span>`;
      return escapeHtml(n.toLocaleString("en-US", { maximumFractionDigits: 4 }));
    }
    if (colType === "percent") {
      const n = Number(rawVal);
      return Number.isFinite(n) ? escapeHtml(fmtPct(n, 1)) : `<span class="field-hint">—</span>`;
    }
    if (colType === "badge" || colType === "flag") {
      const str = String(rawVal);
      const low = str.toLowerCase();
      let cls = "badge-muted";
      if (low.includes("missing") || low.includes("unverified") || low.includes("opening")) {
        cls = "badge-amber";
      } else if (low === "verified" || low === "long-term" || low === "taxable") {
        cls = "badge-green";
      }
      const detail = colType === "flag" && row?.basis_flag_detail ? ` · ${row.basis_flag_detail}` : "";
      return `<span class="${cls}">${escapeHtml(str)}</span>${detail ? `<div class="field-hint">${escapeHtml(detail)}</div>` : ""}`;
    }
    return escapeHtml(String(rawVal));
  }

  function sortReportRows(rows, columns) {
    const list = Array.isArray(rows) ? rows.slice() : [];
    if (!SORT_KEY) return list;
    const col = (Array.isArray(columns) ? columns : []).find((c) => String(c.key) === SORT_KEY);
    const colType = String(col?.col_type || "text");
    const factor = SORT_DIR === "asc" ? 1 : -1;

    return list.sort((a, b) => {
      const va = a?.[SORT_KEY];
      const vb = b?.[SORT_KEY];
      const aNull = va === null || va === undefined || va === "";
      const bNull = vb === null || vb === undefined || vb === "";
      if (aNull && bNull) return 0;
      if (aNull) return 1;
      if (bNull) return -1;
      if (colType === "currency" || colType === "number" || colType === "percent") {
        return factor * (Number(va) - Number(vb));
      }
      return factor * TEXT_COLLATOR.compare(String(va), String(vb));
    });
  }

  function renderSubtotalsHtml(subtotals, columns) {
    if (!Array.isArray(subtotals) || subtotals.length === 0) return "";
    const isCapGains = subtotals.some(
      (st) =>
        st &&
        (Object.prototype.hasOwnProperty.call(st, "price_sold") ||
          Object.prototype.hasOwnProperty.call(st, "price_paid"))
    );
    if (isCapGains) {
      const rowsHtml = subtotals
        .map((st) => {
          const groupLbl = String(
            st.group_label ||
              st.group ||
              (st.group_type === "tax_classification"
                ? "Tax Bucket"
                : st.group_type === "holding_period"
                ? "Holding Period"
                : "")
          );
          const label = String(st.label || "");
          const txCnt = Number(st.tx_count ?? st.transaction_count ?? 0);
          const missCnt = Number(st.missing_basis_count || 0);
          const paidHtml =
            st.price_paid === null || st.price_paid === undefined
              ? `<span class="field-hint">—</span>`
              : escapeHtml(fmtCurrencyExact(st.price_paid));
          const soldHtml =
            st.price_sold === null || st.price_sold === undefined
              ? `<span class="field-hint">—</span>`
              : escapeHtml(fmtCurrencyExact(st.price_sold));
          let gainHtml = `<span class="field-hint">—</span>`;
          if (st.gain_loss !== null && st.gain_loss !== undefined) {
            const g = Number(st.gain_loss);
            const cls = g > 0.004 ? "text-green" : g < -0.004 ? "text-red" : "";
            gainHtml = `<strong class="${cls}">${escapeHtml(fmtSignedCurrencyExact(g))}</strong>`;
          }
          return `
            <tr>
              <th scope="row">${escapeHtml(label)}${groupLbl ? ` <span class="field-hint">(${escapeHtml(groupLbl)})</span>` : ""}</th>
              <td class="num-col">${txCnt.toLocaleString("en-US")}${missCnt > 0 ? ` <span class="badge-amber">${missCnt} missing basis</span>` : ""}</td>
              <td class="num-col">${paidHtml}</td>
              <td class="num-col">${soldHtml}</td>
              <td class="num-col">${gainHtml}</td>
            </tr>`;
        })
        .join("");

      return `
        <div class="sub-card-section" id="report-subtotals-section">
          <h3>Subtotals Breakdown</h3>
          <div tabindex="0" role="region" aria-label="Report subtotals breakdown" class="table-wrapper reports-table-wrapper">
            <table class="data-table" id="report-subtotals-table">
              <thead>
                <tr>
                  <th scope="col">Group</th>
                  <th scope="col" class="num-col">Sales</th>
                  <th scope="col" class="num-col">Price Paid (Cost Basis)</th>
                  <th scope="col" class="num-col">Price Sold (Proceeds)</th>
                  <th scope="col" class="num-col">Realized Gain / Loss</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </div>`;
    }

    const colList = Array.isArray(columns) ? columns : [];
    let subCols = colList
      .slice(1)
      .filter((col) =>
        subtotals.some((st) => st && Object.prototype.hasOwnProperty.call(st, String(col.key || "")))
      );
    if (subCols.length === 0) {
      const skipKeys = new Set([
        "label",
        "key",
        "group",
        "group_label",
        "group_type",
        "missing_basis_count",
      ]);
      const seenKeys = [];
      subtotals.forEach((st) => {
        if (!st || typeof st !== "object") return;
        Object.keys(st).forEach((k) => {
          if (!skipKeys.has(k) && !seenKeys.includes(k)) seenKeys.push(k);
        });
      });
      subCols = seenKeys.map((k) => ({
        key: k,
        label: k.replace(/_/g, " "),
        col_type: k.includes("count") ? "number" : k.includes("pct") ? "percent" : "currency",
        align: "right",
      }));
    }

    const headerCellsHtml = subCols
      .map((col) => {
        const isNum = col.align === "right" || ["currency", "number", "percent"].includes(col.col_type);
        return `<th scope="col"${isNum ? ' class="num-col"' : ""}>${escapeHtml(col.label || col.key)}</th>`;
      })
      .join("");

    const genericRowsHtml = subtotals
      .map((st) => {
        const label = String(st.label || st.group_label || st.group || "Subtotal");
        const groupLbl =
          st.group_label && String(st.group_label) !== label ? String(st.group_label) : "";
        const cells = subCols
          .map((col) => {
            const key = String(col.key || "");
            const isNum =
              col.align === "right" || ["currency", "number", "percent"].includes(col.col_type);
            return `<td${isNum ? ' class="num-col"' : ""}>${formatCellHtml(col, st?.[key], st)}</td>`;
          })
          .join("");
        return `
          <tr>
            <th scope="row">${escapeHtml(label)}${groupLbl ? ` <span class="field-hint">(${escapeHtml(groupLbl)})</span>` : ""}</th>
            ${cells}
          </tr>`;
      })
      .join("");

    return `
      <div class="sub-card-section" id="report-subtotals-section">
        <h3>Subtotals Breakdown</h3>
        <div tabindex="0" role="region" aria-label="Report subtotals breakdown" class="table-wrapper reports-table-wrapper">
          <table class="data-table" id="report-subtotals-table">
            <thead>
              <tr>
                <th scope="col">Group</th>
                ${headerCellsHtml}
              </tr>
            </thead>
            <tbody>${genericRowsHtml}</tbody>
          </table>
        </div>
      </div>`;
  }

  function renderResultBodyHtml(report, result) {
    if (REPORT_ERROR) {
      return `<div class="dialog-error-banner" id="report-error-banner" role="alert">${escapeHtml(REPORT_ERROR)}</div>`;
    }
    if (IS_RUNNING && !result) {
      return `<p class="field-hint" id="report-loading-status">Running ${escapeHtml(report.title || report.report_id)}…</p>`;
    }
    if (!result) {
      return `<p class="field-hint">Select filters above and click Run Report.</p>`;
    }

    const noticeText = String(result.notice || report.notice || "").trim();
    const noticeHtml = noticeText
      ? `<div class="reports-notice-banner" id="report-notice-banner">${escapeHtml(noticeText)}</div>`
      : "";

    const warnings = Array.isArray(result.warnings) ? result.warnings : [];
    const excludedHiddenWarnings = warnings.filter((w) => w && w.warning_type === "excluded_hidden_accounts");
    const otherWarnings = warnings.filter((w) => !w || w.warning_type !== "excluded_hidden_accounts");

    const excludedHiddenHtml =
      excludedHiddenWarnings.length > 0
        ? excludedHiddenWarnings
            .map((w) => {
              const hiddenIds = Array.isArray(w.account_ids)
                ? w.account_ids.map(Number).filter((n) => Number.isFinite(n) && n > 0)
                : [];
              const btnHtml =
                hiddenIds.length > 0
                  ? `<div class="button-row" style="margin-top:0.45rem;">
                      <button type="button" class="btn btn-sm" id="btn-report-include-hidden-accounts" data-include-hidden-account-ids="${escapeHtml(
                        hiddenIds.join(",")
                      )}">Show &amp; Include Hidden ${hiddenIds.length === 1 ? "Account" : `Accounts (${hiddenIds.length})`}</button>
                    </div>`
                  : "";
              return `<div class="ui-warning-box reports-warning-box" id="report-excluded-hidden-banner" role="alert">
                <strong>${escapeHtml(w.title || "Hidden accounts with activity excluded")}</strong>
                <p style="margin:0.25rem 0 0;">${escapeHtml(w.message || w.detail || "")}</p>
                ${btnHtml}
              </div>`;
            })
            .join("")
        : "";

    const warningsHtml =
      otherWarnings.length > 0
        ? `<div class="ui-warning-box reports-warning-box" id="report-warnings-banner" role="alert">
            <strong>Missing Cost Basis / Data Callouts (${otherWarnings.length})</strong>
            <ul class="reports-warning-list">
              ${otherWarnings
                .map((w) => {
                  if (w.ticker && w.detail) {
                    const procTxt =
                      w.price_sold !== null && w.price_sold !== undefined
                        ? `, ${fmtCurrencyExact(w.price_sold)} proceeds`
                        : "";
                    return `<li><strong>${escapeHtml(w.posted_date || "")} · ${escapeHtml(
                      w.account_name || ""
                    )} · ${escapeHtml(w.ticker)}</strong> (${escapeHtml(
                      String(w.shares_sold ?? "")
                    )} sh${escapeHtml(procTxt)}): ${escapeHtml(w.detail)}</li>`;
                  }
                  const title = w.title ? `<strong>${escapeHtml(w.title)}:</strong> ` : "";
                  const msg = escapeHtml(w.message || w.detail || JSON.stringify(w));
                  return `<li>${title}${msg}</li>`;
                })
                .join("")}
            </ul>
          </div>`
        : "";

    const summaryCards = Array.isArray(result.summary_cards) ? result.summary_cards : [];
    const formatSummaryValue = (card) => {
      if (card.display_value !== undefined && card.display_value !== null) {
        return String(card.display_value);
      }
      if (card.value === null || card.value === undefined || card.value === "") {
        return "—";
      }
      const fmt = String(card.format || "");
      const num = Number(card.value);
      if (fmt === "currency" && Number.isFinite(num)) {
        if (String(card.key || "").includes("gain")) return fmtSignedCurrencyExact(num);
        return fmtCurrencyExact(num);
      }
      if (fmt === "percent" && Number.isFinite(num)) return fmtPct(num, 1);
      if ((fmt === "count" || fmt === "number") && Number.isFinite(num)) {
        return num.toLocaleString("en-US");
      }
      return String(card.value);
    };
    const summaryHtml =
      summaryCards.length > 0
        ? `<div class="kpi-strip" id="report-summary-cards">
            ${summaryCards
              .map((card) => {
                let valCls =
                  card.tone === "positive"
                    ? "text-green"
                    : card.tone === "negative"
                    ? "text-red"
                    : card.tone === "warning"
                    ? "text-amber"
                    : "";
                if (!valCls && String(card.key || "").includes("gain") && card.value !== null && card.value !== undefined) {
                  const n = Number(card.value);
                  if (Number.isFinite(n)) valCls = n > 0.004 ? "text-green" : n < -0.004 ? "text-red" : "";
                }
                const sub = card.subtext || card.subtitle || "";
                return `
                  <div class="kpi-box">
                    <div class="kpi-label">${escapeHtml(card.label || "")}</div>
                    <div class="kpi-value ${valCls}">${escapeHtml(formatSummaryValue(card))}</div>
                    ${sub ? `<div class="kpi-sub">${escapeHtml(sub)}</div>` : ""}
                  </div>`;
              })
              .join("")}
          </div>`
        : "";

    const charts = Array.isArray(result.charts) ? result.charts : [];
    const showChart = ACTIVE_DISPLAY_MODE === "chart" || ACTIVE_DISPLAY_MODE === "both";
    const chartSectionHtml = `
      <div class="sub-card-section" id="report-chart-section" ${showChart ? "" : "hidden"}>
        ${
          charts.length > 0
            ? charts
                .map(
                  (c, idx) => `
                  <div class="reports-chart-card">
                    ${c.title ? `<h3 class="mosaic-panel-title">${escapeHtml(c.title)}</h3>` : ""}
                    <div id="report-plotly-host-${idx}" class="plotly-chart-host reports-chart-host" role="img" aria-label="${escapeHtml(
                    c.title || report.title || "Report chart"
                  )}"></div>
                  </div>`
                )
                .join("")
            : `<p class="field-hint">This report did not return chart series for the selected filters.</p>`
        }
      </div>`;

    const showTable = ACTIVE_DISPLAY_MODE === "table" || ACTIVE_DISPLAY_MODE === "both";
    const columns = Array.isArray(result.columns) && result.columns.length > 0
      ? result.columns
      : Array.isArray(report.columns)
      ? report.columns
      : [];
    const rawRows = Array.isArray(result.rows) ? result.rows : [];
    const rows = sortReportRows(rawRows, columns);
    const totals = result.totals && typeof result.totals === "object" ? result.totals : {};

    const theadHtml = columns
      .map((col) => {
        const key = String(col.key || "");
        const isNum = col.align === "right" || ["currency", "number", "percent"].includes(col.col_type);
        const cls = isNum ? ' class="num-col"' : "";
        const isSorted = SORT_KEY === key;
        const ariaSort = isSorted ? ` aria-sort="${SORT_DIR === "asc" ? "ascending" : "descending"}"` : "";
        const sortIcon = isSorted ? (SORT_DIR === "asc" ? "▲" : "▼") : "⇅";
        if (col.sortable !== false) {
          return `<th scope="col"${cls}${ariaSort}><button type="button" class="table-sort-btn" data-report-sort="${escapeHtml(
            key
          )}" aria-label="Sort by ${escapeHtml(col.label || key)}"><span>${escapeHtml(
            col.label || key
          )}</span><span class="sort-indicator" aria-hidden="true">${sortIcon}</span></button></th>`;
        }
        return `<th scope="col"${cls}>${escapeHtml(col.label || key)}</th>`;
      })
      .join("");

    const tbodyHtml =
      rows.length > 0
        ? rows
            .map((r) => {
              const cellsHtml = columns
                .map((col, idx) => {
                  const key = String(col.key || "");
                  const colType = String(col.col_type || "text");
                  const isNum = col.align === "right" || ["currency", "number", "percent"].includes(colType);
                  const classes = [];
                  if (isNum) classes.push("num-col");
                  if (colType === "date") classes.push("register-date-cell");
                  const clsAttr = classes.length > 0 ? ` class="${classes.join(" ")}"` : "";
                  const content = formatCellHtml(col, r?.[key], r);
                  if (idx === 0) {
                    return `<th scope="row"${clsAttr}>${content}</th>`;
                  }
                  return `<td${clsAttr}>${content}</td>`;
                })
                .join("");
              return `<tr>${cellsHtml}</tr>`;
            })
            .join("")
        : `<tr><td colspan="${Math.max(1, columns.length)}">No matching rows found for the selected filters.</td></tr>`;

    let tfootHtml = "";
    if (rows.length > 0 && Object.keys(totals).length > 0 && columns.length > 0) {
      const footerCells = columns
        .map((col, idx) => {
          const key = String(col.key || "");
          const isNum = col.align === "right" || ["currency", "number", "percent"].includes(col.col_type);
          const clsAttr = isNum ? ' class="num-col"' : "";
          if (idx === 0) {
            const cnt = Number(totals.transaction_count ?? rows.length);
            return `<th scope="row">Totals (${cnt.toLocaleString("en-US")})</th>`;
          }
          if (Object.prototype.hasOwnProperty.call(totals, key)) {
            const val = totals[key];
            if (val === null || val === undefined) {
              return `<td${clsAttr}><span class="field-hint">—</span></td>`;
            }
            return `<td${clsAttr}>${formatCellHtml(col, val, totals)}</td>`;
          }
          return `<td${clsAttr}></td>`;
        })
        .join("");
      tfootHtml = `<tfoot><tr>${footerCells}</tr></tfoot>`;
    }

    const tableSectionHtml = `
      <div class="sub-card-section" id="report-table-section" ${showTable ? "" : "hidden"}>
        ${renderSubtotalsHtml(result.subtotals, columns)}
        <div tabindex="0" role="region" aria-label="${escapeHtml(report.title || "Report")} rows" class="table-wrapper reports-table-wrapper">
          <table class="data-table" id="report-detail-table">
            <thead><tr>${theadHtml}</tr></thead>
            <tbody>${tbodyHtml}</tbody>
            ${tfootHtml}
          </table>
        </div>
      </div>`;

    return `${noticeHtml}${excludedHiddenHtml}${warningsHtml}${summaryHtml}${chartSectionHtml}${tableSectionHtml}`;
  }

  function renderReportsPanelDom() {
    const panel = document.getElementById("reports-panel");
    if (!panel) return;

    if (isReadOnlyMode()) {
      const modeName = WC.state.runtimeConfig?.mode === "snapshot" ? "read-only snapshot" : "static web showcase";
      panel.innerHTML = `
        <article class="widget-card is-wide" id="reports-static-notice">
          <header><div><h2>Live Local Server Required for Interactive Reports</h2></div></header>
          <p class="field-hint">
            You are viewing a ${escapeHtml(modeName)}. Interactive reports run 64-bit Python queries directly
            against your local SQLite register on the local Ebenezer Money server, so live report execution is disabled here.
          </p>
        </article>`;
      return;
    }

    const visible = getVisibleReports();
    const hiddenList = getHiddenReports();
    const selected = getSelectedReport();

    const pickerPillsHtml = visible
      .map((r) => {
        const rid = String(r.report_id);
        const isSel = selected && String(selected.report_id) === rid;
        return `
          <button type="button" class="stage-pill ${isSel ? "active is-active" : ""}" aria-pressed="${
          isSel ? "true" : "false"
        }" data-select-report="${escapeHtml(rid)}">
            <span>${escapeHtml(r.title || rid)}</span>
          </button>`;
      })
      .join("");

    const hiddenBarHtml =
      hiddenList.length > 0
        ? `<details class="eb-accordion reports-hidden-accordion" id="reports-hidden-accordion" ${
            HIDDEN_ACCORDION_OPEN ? "open" : ""
          }>
            <summary><span>Hidden reports (${hiddenList.length})</span></summary>
            <div class="eb-accordion-body reports-hidden-list">
              ${hiddenList
                .map(
                  (hr) => `
                  <div class="reports-hidden-row">
                    <span><strong>${escapeHtml(hr.title || hr.report_id)}</strong></span>
                    <button type="button" class="btn btn-sm" data-unhide-report="${escapeHtml(
                      hr.report_id
                    )}">Restore</button>
                  </div>`
                )
                .join("")}
            </div>
          </details>`
        : "";

    let mainReportCardHtml = "";
    if (!selected) {
      mainReportCardHtml = `
        <article class="widget-card is-wide" id="reports-empty-state">
          <header><div><h2>No Visible Reports</h2></div></header>
          <p class="field-hint">
            All available reports are currently hidden. Restore a report from <strong>Hidden reports</strong> above.
          </p>
        </article>`;
    } else {
      const filtersHtml = (Array.isArray(selected.filters) ? selected.filters : [])
        .map(renderFilterControlHtml)
        .join("");

      const allowedModes = ["table", "chart", "both"];
      const modePillsHtml = allowedModes
        .map((m) => {
          const isAct = ACTIVE_DISPLAY_MODE === m;
          const lbl = m === "table" ? "Table" : m === "chart" ? "Chart" : "Both";
          return `<button type="button" class="pill-btn ${isAct ? "is-active" : ""}" data-report-display-mode="${m}" aria-pressed="${
            isAct ? "true" : "false"
          }">${lbl}</button>`;
        })
        .join("");

      const allowedCharts =
        Array.isArray(selected.allowed_chart_types) && selected.allowed_chart_types.length > 0
          ? selected.allowed_chart_types
          : ["grouped_bar", "stacked_bar", "bar", "line", "pie"];
      const chartTypeOptsHtml = allowedCharts
        .map((ct) => {
          const cKey = String(ct);
          const lbl = CHART_TYPE_LABELS[cKey] || cKey;
          return `<option value="${escapeHtml(cKey)}" ${cKey === ACTIVE_CHART_TYPE ? "selected" : ""}>${escapeHtml(
            lbl
          )}</option>`;
        })
        .join("");
      const chartTypeDisabled = ACTIVE_DISPLAY_MODE === "table";

      const csvBtnHtml =
        selected.supports_csv !== false
          ? `<button type="button" class="btn btn-sm" id="btn-report-export-csv">Export CSV</button>`
          : "";

      mainReportCardHtml = `
        <article class="widget-card is-wide" id="reports-active-card" data-report-id="${escapeHtml(
          selected.report_id
        )}">
          <header>
            <div>
              <h2>${escapeHtml(selected.title || selected.report_id)}</h2>
              ${
                selected.subtitle || selected.description
                  ? `<p class="field-hint">${escapeHtml(selected.subtitle || selected.description)}</p>`
                  : ""
              }
            </div>
            <div class="reports-header-actions">
              <div class="pill-group" id="report-display-mode-group" role="group" aria-label="Report display mode">${modePillsHtml}</div>
              <div class="chart-controls-inline">
                <label for="report-chart-type-select" class="field-hint">Chart:</label>
                <select id="report-chart-type-select" class="inline-control" aria-label="Report chart type" ${
                  chartTypeDisabled ? "disabled" : ""
                }>${chartTypeOptsHtml}</select>
              </div>
              ${csvBtnHtml}
              <button type="button" class="btn btn-sm" id="btn-report-hide">Hide report</button>
            </div>
          </header>

          <search class="reports-filter-bar" aria-label="Report filters">
            <div class="reports-filter-controls">${filtersHtml}</div>
            <div class="reports-filter-actions">
              <button type="button" class="btn btn-primary btn-sm" id="btn-report-run">Run Report</button>
              <button type="button" class="btn btn-sm" id="btn-report-reset-filters">Reset</button>
              <button type="button" class="btn btn-sm" id="btn-report-save-preset">Save Preset</button>
            </div>
          </search>

          <div id="report-results-container" class="reports-results-container">
            ${renderResultBodyHtml(selected, ACTIVE_RESULT)}
          </div>
        </article>`;
    }

    panel.innerHTML = `
      <div class="reports-picker-section">
        ${pickerPillsHtml ? `<div class="reports-picker-row" role="group" aria-label="Available reports">${pickerPillsHtml}</div>` : ""}
        ${hiddenBarHtml}
      </div>
      ${mainReportCardHtml}`;

    if (WC.bounds && typeof WC.bounds.applyInputBounds === "function") {
      try {
        WC.bounds.applyInputBounds(panel);
      } catch (_) {
        // Bounds token hydrated once backend models land
      }
    }
    initPopovers(panel);
    mountCharts();
  }

  async function fetchCatalog({ preserveSelection = true } = {}) {
    if (isReadOnlyMode()) return CATALOG_DATA;
    if (CATALOG_INFLIGHT) return CATALOG_INFLIGHT;

    CATALOG_INFLIGHT = (async () => {
      const prevId = preserveSelection ? SELECTED_REPORT_ID : "";
      const data = await WC.api.fetchJson("/api/reports");
      CATALOG_DATA = {
        reports: Array.isArray(data?.reports) ? data.reports : [],
        hidden_reports: Array.isArray(data?.hidden_reports) ? data.hidden_reports : [],
        accounts: Array.isArray(data?.accounts) ? data.accounts : [],
      };
      CATALOG_LOADED = true;

      const hashId = reportIdFromHash();
      const visible = getVisibleReports();
      const target =
        (hashId && visible.find((r) => String(r.report_id) === hashId)) ||
        (prevId && visible.find((r) => String(r.report_id) === prevId)) ||
        visible[0] ||
        null;
      const changedReport = !target || String(target.report_id) !== prevId;
      applyReportSelectionState(target, { resetFilters: changedReport });
      return CATALOG_DATA;
    })().finally(() => {
      CATALOG_INFLIGHT = null;
    });

    return CATALOG_INFLIGHT;
  }

  async function executeSelectedReport() {
    if (isReadOnlyMode()) return null;
    const report = getSelectedReport();
    if (!report) {
      ACTIVE_RESULT = null;
      renderReportsPanelDom();
      return null;
    }

    const startVal = String(ACTIVE_FILTERS.start_date || "").trim();
    const endVal = String(ACTIVE_FILTERS.end_date || "").trim();
    if (startVal && endVal && startVal > endVal) {
      REPORT_ERROR = "Start date cannot be after end date.";
      renderReportsPanelDom();
      showNotice(REPORT_ERROR, true);
      return null;
    }

    const seq = ++RUN_SEQ;
    IS_RUNNING = true;
    REPORT_ERROR = "";
    renderReportsPanelDom();
    try {
      const res = await WC.api.fetchJson(
        `/api/reports/${encodeURIComponent(report.report_id)}/run`,
        {
          method: "POST",
          body: JSON.stringify({ filters: ACTIVE_FILTERS }),
        }
      );
      if (seq !== RUN_SEQ) return null;
      ACTIVE_RESULT = res;
      if (res && res.applied_filters && typeof res.applied_filters === "object") {
        Object.entries(res.applied_filters).forEach(([k, v]) => {
          if (v !== undefined) ACTIVE_FILTERS[k] = Array.isArray(v) ? v.slice() : v;
        });
      }
      IS_RUNNING = false;
      renderReportsPanelDom();
      return res;
    } catch (err) {
      if (seq !== RUN_SEQ) return null;
      IS_RUNNING = false;
      REPORT_ERROR = (err && (err.userMessage || err.message)) || String(err);
      renderReportsPanelDom();
      showNotice(REPORT_ERROR, true);
      return null;
    }
  }

  async function render(_panelEl, opts = {}) {
    if (isReadOnlyMode()) {
      renderReportsPanelDom();
      return undefined;
    }
    try {
      if (!CATALOG_LOADED || opts?.forceCatalogReload) {
        await fetchCatalog({ preserveSelection: true });
      } else {
        const hashId = reportIdFromHash();
        if (hashId && hashId !== SELECTED_REPORT_ID) {
          const matched = getVisibleReports().find((r) => String(r.report_id) === hashId);
          if (matched) {
            applyReportSelectionState(matched, { resetFilters: true });
          }
        }
      }
      renderReportsPanelDom();
      if (getSelectedReport() && (!ACTIVE_RESULT || opts?.fromHashChange)) {
        await executeSelectedReport();
      }
    } catch (err) {
      REPORT_ERROR = (err && (err.userMessage || err.message)) || String(err);
      renderReportsPanelDom();
      showNotice(REPORT_ERROR, true);
    }
    return undefined;
  }

  async function exportSelectedReportCsv() {
    const report = getSelectedReport();
    if (!report || isReadOnlyMode()) return;
    const urlPath = `/api/reports/${encodeURIComponent(report.report_id)}/export.csv`;
    const resp = await fetch(urlPath, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/csv, text/plain;q=0.9, */*;q=0.1",
      },
      body: JSON.stringify({ filters: ACTIVE_FILTERS }),
    });
    if (!resp.ok) {
      let detail = `CSV export failed (HTTP ${resp.status})`;
      try {
        const errJson = await resp.json();
        detail = WC.api.formatApiErrorDetail(errJson, detail);
      } catch (_) {}
      throw new Error(detail);
    }
    const csvText = await resp.text();
    let filename = `${report.report_id}.csv`;
    const disp =
      (resp.headers && typeof resp.headers.get === "function" && resp.headers.get("content-disposition")) ||
      "";
    const fnameMatch = /filename="?([^";\r\n]+)"?/i.exec(disp);
    if (fnameMatch && fnameMatch[1]) filename = fnameMatch[1].trim();

    if (typeof document !== "undefined" && typeof Blob === "function" && typeof URL?.createObjectURL === "function") {
      const blob = new Blob([csvText], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    showNotice(`Exported ${filename}.`, false);
  }

  async function saveSelectedReportPreset() {
    const report = getSelectedReport();
    if (!report || isReadOnlyMode()) return;
    try {
      const updated = await WC.api.fetchJson(
        `/api/reports/${encodeURIComponent(report.report_id)}/config`,
        {
          method: "PATCH",
          body: JSON.stringify({
            default_display_mode: ACTIVE_DISPLAY_MODE,
            default_chart_type: ACTIVE_CHART_TYPE,
            saved_filters: ACTIVE_FILTERS,
            expected_version: report.config_version ?? null,
          }),
        }
      );
      if (updated && updated.version !== undefined) {
        report.config_version = updated.version;
      }
      report.default_display_mode = ACTIVE_DISPLAY_MODE;
      report.default_chart_type = ACTIVE_CHART_TYPE;
      report.saved_filters = JSON.parse(JSON.stringify(ACTIVE_FILTERS));
      if (updated?.state_revision) {
        WC.ui.applyLocalRevisionNumber?.(updated.state_revision);
      }
      showNotice(`Saved filter and view preset for ${report.title || report.report_id}.`, false);
    } catch (err) {
      if (err && err.status === 409) {
        await fetchCatalog({ preserveSelection: true });
        renderReportsPanelDom();
        showNotice("Report preset changed in another tab — reloaded the latest version. Click Save Preset again.", true);
        return;
      }
      throw err;
    }
  }

  async function hideSelectedReport() {
    const report = getSelectedReport();
    if (!report || isReadOnlyMode()) return;
    await withGlobalBusy("Hiding report…", async () => {
      await WC.api.fetchJson(`/api/reports/${encodeURIComponent(report.report_id)}/hide`, {
        method: "POST",
        body: JSON.stringify({ expected_version: report.config_version ?? null }),
      });
      ACTIVE_RESULT = null;
      await fetchCatalog({ preserveSelection: false });
      HIDDEN_ACCORDION_OPEN = true;
      renderReportsPanelDom();
      if (getSelectedReport()) {
        await executeSelectedReport();
      }
      showNotice(`Hid "${report.title || report.report_id}". Restore it anytime under Hidden reports.`, false);
    });
  }

  async function unhideReportById(reportId) {
    if (!reportId || isReadOnlyMode()) return;
    const hiddenItem = getHiddenReports().find((r) => String(r.report_id) === String(reportId));
    await withGlobalBusy("Restoring report…", async () => {
      await WC.api.fetchJson(`/api/reports/${encodeURIComponent(reportId)}/unhide`, {
        method: "POST",
        body: JSON.stringify({ expected_version: hiddenItem?.config_version ?? null }),
      });
      await fetchCatalog({ preserveSelection: false });
      const restored = getVisibleReports().find((r) => String(r.report_id) === String(reportId));
      if (restored) {
        applyReportSelectionState(restored, { resetFilters: true });
      }
      renderReportsPanelDom();
      if (getSelectedReport()) {
        await executeSelectedReport();
      }
      showNotice(`Restored "${restored?.title || reportId}".`, false);
    });
  }

  function init() {
    const panel = document.getElementById("reports-panel");
    if (!panel || panel.__wcReportsBound) return;
    panel.__wcReportsBound = true;

    panel.addEventListener("toggle", (e) => {
      if (e.target?.id === "reports-hidden-accordion") {
        HIDDEN_ACCORDION_OPEN = Boolean(e.target.open);
      }
    }, true);

    panel.addEventListener(
      "click",
      runUiAsync(async (e) => {
        if (WC.state.busyDepth > 0) return;

        const selectReportBtn = e.target.closest("[data-select-report]");
        if (selectReportBtn) {
          const rid = String(selectReportBtn.getAttribute("data-select-report") || "");
          const rep = getVisibleReports().find((r) => String(r.report_id) === rid);
          if (rep) {
            applyReportSelectionState(rep, { resetFilters: true });
            ACTIVE_RESULT = null;
            WC.nav?.replaceHashInPlace?.(`#reports/${encodeURIComponent(rid)}`);
            await executeSelectedReport();
          }
          return;
        }

        const unhideBtn = e.target.closest("[data-unhide-report]");
        if (unhideBtn) {
          await unhideReportById(unhideBtn.getAttribute("data-unhide-report"));
          return;
        }

        const modeBtn = e.target.closest("[data-report-display-mode]");
        if (modeBtn) {
          const nextMode = String(modeBtn.getAttribute("data-report-display-mode") || "table");
          if (["table", "chart", "both"].includes(nextMode)) {
            ACTIVE_DISPLAY_MODE = nextMode;
            renderReportsPanelDom();
          }
          return;
        }

        const sortBtn = e.target.closest("[data-report-sort]");
        if (sortBtn) {
          const nextKey = String(sortBtn.getAttribute("data-report-sort") || "");
          if (nextKey) {
            if (SORT_KEY === nextKey) {
              SORT_DIR = SORT_DIR === "asc" ? "desc" : "asc";
            } else {
              SORT_KEY = nextKey;
              SORT_DIR = "asc";
            }
            renderReportsPanelDom();
          }
          return;
        }

        const includeHiddenBtn = e.target.closest("#btn-report-include-hidden-accounts");
        if (includeHiddenBtn) {
          const report = getSelectedReport();
          const fSpec = (report?.filters || []).find((f) => f.filter_type === "account_multi");
          if (fSpec) {
            const rawIds = String(includeHiddenBtn.getAttribute("data-include-hidden-account-ids") || "")
              .split(",")
              .map((s) => Number(s.trim()))
              .filter((n) => Number.isFinite(n) && n > 0);
            SHOW_HIDDEN_ACCOUNTS_BY_KEY[fSpec.key] = true;
            const merged = Array.from(
              new Set([...(Array.isArray(ACTIVE_FILTERS[fSpec.key]) ? ACTIVE_FILTERS[fSpec.key].map(Number) : []), ...rawIds])
            );
            ACTIVE_FILTERS[fSpec.key] = merged;
            await executeSelectedReport();
          }
          return;
        }

        if (e.target.closest("#btn-report-accounts-taxable")) {
          const report = getSelectedReport();
          const fSpec = (report?.filters || []).find((f) => f.filter_type === "account_multi");
          if (fSpec) {
            const { visible } = getVisibleAccountsForFilter(fSpec, ACTIVE_FILTERS[fSpec.key]);
            const taxIds = visible
              .filter((a) => String(a.account_type || "").toLowerCase() === "taxable")
              .map((a) => Number(a.id));
            ACTIVE_FILTERS[fSpec.key] = taxIds;
            panel.querySelectorAll(`input[data-account-filter-key="${fSpec.key}"]`).forEach((chk) => {
              chk.checked = taxIds.includes(Number(chk.getAttribute("data-report-account-id")));
            });
            const toggleBtn = document.getElementById("btn-report-accounts-toggle");
            if (toggleBtn) toggleBtn.textContent = `${formatAccountMultiSummary(fSpec, taxIds)} ▾`;
          }
          return;
        }

        if (e.target.closest("#btn-report-accounts-all")) {
          const report = getSelectedReport();
          const fSpec = (report?.filters || []).find((f) => f.filter_type === "account_multi");
          if (fSpec) {
            const { visible } = getVisibleAccountsForFilter(fSpec, ACTIVE_FILTERS[fSpec.key]);
            const allIds = visible.map((a) => Number(a.id));
            ACTIVE_FILTERS[fSpec.key] = allIds;
            panel.querySelectorAll(`input[data-account-filter-key="${fSpec.key}"]`).forEach((chk) => {
              chk.checked = true;
            });
            const toggleBtn = document.getElementById("btn-report-accounts-toggle");
            if (toggleBtn) toggleBtn.textContent = `${formatAccountMultiSummary(fSpec, allIds)} ▾`;
          }
          return;
        }

        if (e.target.closest("#btn-report-accounts-apply")) {
          closeOpenPopovers?.();
          await executeSelectedReport();
          return;
        }

        if (e.target.closest("#btn-report-run")) {
          await executeSelectedReport();
          return;
        }

        if (e.target.closest("#btn-report-reset-filters")) {
          const report = getSelectedReport();
          if (report) {
            ACTIVE_FILTERS = buildInitialFiltersForReport(report, { ignoreSaved: true });
            await executeSelectedReport();
          }
          return;
        }

        if (e.target.closest("#btn-report-save-preset")) {
          await saveSelectedReportPreset();
          return;
        }

        if (e.target.closest("#btn-report-export-csv")) {
          await exportSelectedReportCsv();
          return;
        }

        if (e.target.closest("#btn-report-hide")) {
          await hideSelectedReport();
        }
      })
    );

    panel.addEventListener(
      "change",
      runUiAsync(async (e) => {
        const target = e.target;
        if (!target) return;

        if (target.id === "report-chart-type-select") {
          ACTIVE_CHART_TYPE = String(target.value || "grouped_bar");
          renderReportsPanelDom();
          return;
        }

        const showHiddenKey = target.getAttribute("data-report-show-hidden-accounts");
        if (showHiddenKey !== null) {
          const showChecked = Boolean(target.checked);
          SHOW_HIDDEN_ACCOUNTS_BY_KEY[showHiddenKey] = showChecked;
          const report = getSelectedReport();
          const fSpec = (report?.filters || []).find((f) => f.key === showHiddenKey);
          if (fSpec) {
            if (!showChecked) {
              const closedIdSet = new Set(
                getEligibleAccountsForFilter(fSpec)
                  .filter((a) => Boolean(a.is_closed))
                  .map((a) => Number(a.id))
              );
              ACTIVE_FILTERS[showHiddenKey] = (
                Array.isArray(ACTIVE_FILTERS[showHiddenKey]) ? ACTIVE_FILTERS[showHiddenKey] : []
              )
                .map(Number)
                .filter((id) => !closedIdSet.has(id));
            }
            const checklistEl = panel.querySelector(
              `.reports-accounts-checklist[data-account-checklist-key="${showHiddenKey}"]`
            );
            if (checklistEl) {
              checklistEl.innerHTML = buildAccountChecklistHtml(fSpec, ACTIVE_FILTERS[showHiddenKey]);
            }
            const toggleBtn = document.getElementById("btn-report-accounts-toggle");
            if (toggleBtn) {
              toggleBtn.textContent = `${formatAccountMultiSummary(fSpec, ACTIVE_FILTERS[showHiddenKey])} ▾`;
            }
          }
          return;
        }

        const acctIdAttr = target.getAttribute("data-report-account-id");
        if (acctIdAttr !== null) {
          const fKey = String(target.getAttribute("data-account-filter-key") || "account_ids");
          const checkedIds = Array.from(
            panel.querySelectorAll(`input[data-account-filter-key="${fKey}"]`)
          )
            .filter((chk) => Boolean(chk.checked))
            .map((chk) => Number(chk.getAttribute("data-report-account-id")));
          ACTIVE_FILTERS[fKey] = checkedIds;
          const report = getSelectedReport();
          const fSpec = (report?.filters || []).find((f) => f.key === fKey);
          const toggleBtn = document.getElementById("btn-report-accounts-toggle");
          if (toggleBtn && fSpec) {
            toggleBtn.textContent = `${formatAccountMultiSummary(fSpec, checkedIds)} ▾`;
          }
          return;
        }

        const fKey = target.getAttribute("data-report-filter");
        if (!fKey) return;
        const fType = target.getAttribute("data-filter-type") || "text";
        if (fType === "boolean") {
          ACTIVE_FILTERS[fKey] = Boolean(target.checked);
          await executeSelectedReport();
          return;
        }
        if (fType === "number") {
          const raw = String(target.value ?? "").trim();
          ACTIVE_FILTERS[fKey] = raw === "" ? null : Number(raw);
          return;
        }
        const val = String(target.value ?? "");
        ACTIVE_FILTERS[fKey] = val;

        if (fType === "calendar_year") {
          if (/^\d{4}$/.test(val)) {
            if (Object.prototype.hasOwnProperty.call(ACTIVE_FILTERS, "start_date")) {
              ACTIVE_FILTERS.start_date = `${val}-01-01`;
            }
            if (Object.prototype.hasOwnProperty.call(ACTIVE_FILTERS, "end_date")) {
              ACTIVE_FILTERS.end_date = `${val}-12-31`;
            }
          } else if (val === "all" || val === "last_12m" || val === "ytd") {
            if (Object.prototype.hasOwnProperty.call(ACTIVE_FILTERS, "start_date")) {
              ACTIVE_FILTERS.start_date = "";
            }
            if (Object.prototype.hasOwnProperty.call(ACTIVE_FILTERS, "end_date")) {
              ACTIVE_FILTERS.end_date = "";
            }
          }
          await executeSelectedReport();
          return;
        }

        if (fType === "date") {
          if (Object.prototype.hasOwnProperty.call(ACTIVE_FILTERS, "calendar_year")) {
            ACTIVE_FILTERS.calendar_year = "custom";
          }
          await executeSelectedReport();
          return;
        }

        if (fType === "select") {
          await executeSelectedReport();
        }
      })
    );

    panel.addEventListener("input", (e) => {
      const target = e.target;
      if (!target) return;
      const fKey = target.getAttribute("data-report-filter");
      if (!fKey) return;
      const fType = target.getAttribute("data-filter-type") || "text";
      if (fType === "text") {
        ACTIVE_FILTERS[fKey] = String(target.value ?? "");
      } else if (fType === "number") {
        const raw = String(target.value ?? "").trim();
        ACTIVE_FILTERS[fKey] = raw === "" ? null : Number(raw);
      }
    });
  }

  function onStateUpdated({ resetDirtyForms } = {}) {
    if (resetDirtyForms) {
      CATALOG_LOADED = false;
      ACTIVE_RESULT = null;
      REPORT_ERROR = "";
    } else if (WC.state.activeTab === "reports" && !WC.state.activeLegalSlug && !isReadOnlyMode()) {
      CATALOG_LOADED = false;
    }
  }

  function onExit() {
    closeOpenPopovers?.();
  }

  WC.registerTab("reports", {
    init,
    render,
    onExit,
    mountCharts,
    onStateUpdated,
  });
})();
