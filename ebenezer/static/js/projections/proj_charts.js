/**
 * Ebenezer Money Projections Plotly Charts & Mosaic (`projections/proj_charts.js`)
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
  const { buildCleanLogCurrencyAxis, resolveLogFloorDollars, fmtCompactCurrency } = WC.charts;
  const S = P.state;

  function createConeSeriesMappers(isLog, logFloor) {
    // Apply logFloor strictly to the y-axis range, never clamping positive trace data.
    const dropY = logFloor * 0.1;
    const toBandPlotY = (arr) =>
      (arr || []).map((v) => {
        const num = Number(v || 0);
        if (!isLog) return Math.max(0, num);
        return num > 0 ? num : dropY;
      });
    const toLinePlotY = (arr) =>
      (arr || []).map((v, i) => {
        const num = Number(v || 0);
        if (!isLog) return Math.max(0, num);
        if (num > 0) return num;
        const prev = i > 0 ? Number(arr[i - 1] || 0) : 0;
        return prev > 0 ? dropY : null;
      });
    const toAxisEnvelopeY = (arr) =>
      (arr || []).map((v) => {
        const num = Number(v || 0);
        return isLog ? Math.max(logFloor, num) : Math.max(0, num);
      });
    const toHover = (arr) =>
      (arr || []).map((v) => {
        const num = Number(v || 0);
        return num <= 0 ? "$0 (Depleted)" : fmtCurrency(num);
      });
    return { dropY, toBandPlotY, toLinePlotY, toAxisEnvelopeY, toHover };
  }

  function buildPercentileFanBandTraces({
    xVals, p10, p25, p75, p90, wc, toBandPlotY, toHover, p10HoverPrefix = "10th pct",
  }) {
    const transparentLine = { width: 0, color: wc.paper_bgcolor };
    return [
      {
        type: "scatter", mode: "lines", name: "90th pct upper",
        x: xVals, y: toBandPlotY(p90), line: transparentLine, showlegend: false,
        customdata: toHover(p90), hovertemplate: "90th pct: %{customdata}<extra></extra>",
      },
      {
        type: "scatter", mode: "lines", name: "10th–90th pct range",
        x: xVals, y: toBandPlotY(p10), fill: "tonexty",
        fillcolor: WC.rgba(wc.band_outer_fill, wc.band_outer_alpha ?? 0.28), line: transparentLine,
        customdata: toHover(p10), hovertemplate: `${p10HoverPrefix}: %{customdata}<extra></extra>`,
      },
      {
        type: "scatter", mode: "lines", name: "75th pct upper",
        x: xVals, y: toBandPlotY(p75), line: transparentLine, showlegend: false,
        customdata: toHover(p75), hovertemplate: "75th pct: %{customdata}<extra></extra>",
      },
      {
        type: "scatter", mode: "lines", name: "25th–75th pct core band",
        x: xVals, y: toBandPlotY(p25), fill: "tonexty",
        fillcolor: WC.rgba(wc.band_inner_fill, wc.band_inner_alpha ?? 0.46), line: transparentLine,
        customdata: toHover(p25), hovertemplate: "25th pct: %{customdata}<extra></extra>",
      },
    ];
  }

  function buildDecumFailureOverlayTraces({
    xVals, activeCone, wc, isLog, dropY, toBandPlotY, toHover,
  }) {
    const failCount = Math.max(0, Math.trunc(Number(activeCone?.failure_count || 0)));
    const totalRuns = Math.max(0, Math.trunc(Number(activeCone?.total_runs || 0)));
    const rawPaths = Array.isArray(activeCone?.failure_paths) ? activeCone.failure_paths : [];
    if (failCount <= 0 || rawPaths.length === 0 || xVals.length === 0) return [];
    const traces = [];
    const transparentLine = { width: 0, color: wc.paper_bgcolor };
    const fMin = activeCone?.failure_min || [];
    const fMax = activeCone?.failure_max || [];
    if (failCount >= 2 && fMin.length === xVals.length && fMax.length === xVals.length) {
      traces.push(
        {
          type: "scatter", mode: "lines", name: "Depleted path upper",
          x: xVals, y: toBandPlotY(fMax), line: transparentLine, showlegend: false, hoverinfo: "skip",
        },
        {
          type: "scatter", mode: "lines", name: "Depleted path range",
          x: xVals, y: toBandPlotY(fMin), fill: "tonexty",
          fillcolor: WC.rgba(wc.failure_band_fill, wc.failure_band_alpha ?? 0.14),
          line: transparentLine, showlegend: false, customdata: toHover(fMin), hoverinfo: "skip",
        }
      );
    }
    const alpha = failCount <= 5 ? 0.58 : failCount <= 20 ? 0.42 : failCount <= 60 ? 0.28 : 0.16;
    const shown = rawPaths.length;
    const countText = totalRuns > 0 ? `${failCount}/${totalRuns}` : `${failCount}`;
    const label =
      shown < failCount ? `Depleted Paths (${countText}; ${shown} shown)` : `Depleted Paths (${countText})`;
    const floorVal = isLog ? dropY : 0;
    let gx = xVals;
    let gy = [];
    if (shown === 1) {
      const row = Array.isArray(rawPaths[0]) ? rawPaths[0] : [];
      let hitZero = false;
      gy = xVals.map((_, t) => {
        if (hitZero) return null;
        const v = Number(row[t] || 0);
        if (v > 0) return v;
        hitZero = true;
        return floorVal;
      });
    } else {
      gx = [];
      for (let i = 0; i < shown; i += 1) {
        const row = Array.isArray(rawPaths[i]) ? rawPaths[i] : [];
        if (gx.length > 0) { gx.push(null); gy.push(null); }
        const steps = Math.min(xVals.length, row.length);
        for (let t = 0; t < steps; t += 1) {
          const v = Number(row[t] || 0);
          gx.push(xVals[t]);
          if (v > 0) { gy.push(v); } else { gy.push(floorVal); break; }
        }
      }
    }
    traces.push({
      type: "scatter", mode: "lines", name: label, x: gx, y: gy, connectgaps: false,
      line: { color: WC.rgba(wc.failure_path_line, alpha), width: 1.15 }, hoverinfo: "skip",
    });
    return traces;
  }

  function mountAccumulationConeChart(acc, state) {
    const hostEl = document.getElementById("accum-wealth-cone-chart");
    if (!hostEl) return;
    const isNom = P.isNominalDollarsMode(state);
    const cone =
      (isNom ? acc?.nominal_projected_wealth_cone : acc?.projected_wealth_cone) ||
      acc?.projected_wealth_cone ||
      {};
    const years = cone.years || [];
    const p50 = cone.p50 || [];
    if (years.length === 0 || p50.length === 0) {
      hostEl.innerHTML =
        '<p class="field-hint">Add account balances to view your projected accumulation cone.</p>';
      return;
    }
    if (!window.Plotly || typeof window.Plotly.react !== "function") return;

    const cfg = WC.viz();
    const sem = cfg.semantic || {};
    const wc = cfg.wealth_cone || {};
    const cd = cfg.charts || {};
    const accumStartBal = Number(p50[0] || 0);
    const LOG_FLOOR =
      typeof resolveLogFloorDollars === "function"
        ? resolveLogFloorDollars(accumStartBal, wc.survival_floor_dollars)
        : Number(wc.survival_floor_dollars || 1000);
    const isLog = S.PROJECTIONS_CHART_SCALE === "log";
    const compactBp = Number(cd.compact_breakpoint_px || 520);
    const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < compactBp;
    const tickSize = isCompact ? Number(cd.font_size_compact || 10) : Number(cd.font_size_desktop || 11);
    const legendSize = isCompact
      ? Number(cd.legend_font_size_compact || 9.5)
      : Number(cd.legend_font_size_desktop || 11);

    const p10 = cone.p10 || [];
    const p25 = cone.p25 && cone.p25.length === years.length ? cone.p25 : p10;
    const p75 = cone.p75 && cone.p75.length === years.length ? cone.p75 : cone.p90 || [];
    const p90 = cone.p90 || [];

    const targetFiNum = Number(cone.target_fi_number ?? acc?.time_to_fi?.target_fi_number ?? 0);
    const hasTargetFi = Number.isFinite(targetFiNum) && targetFiNum > 0;
    const targetSeriesRaw = hasTargetFi
      ? Array.isArray(cone.target_fi_series) && cone.target_fi_series.length === years.length
        ? cone.target_fi_series
        : years.map(() => targetFiNum)
      : [];

    const wiAccSlice =
      WC.state.whatIfResult?.what_if?.[isNom ? "nominal" : "real"]?.accumulation || null;
    const wiAccYears = Array.isArray(wiAccSlice?.years) ? wiAccSlice.years : [];
    const wiAccP50 = Array.isArray(wiAccSlice?.p50) ? wiAccSlice.p50 : [];
    const hasWiAcc = wiAccYears.length > 0 && wiAccP50.length === wiAccYears.length;

    const accumRawSeries = [p10, p25, p50, p75, p90]
      .concat(hasTargetFi ? [targetSeriesRaw] : [])
      .concat(hasWiAcc ? [wiAccP50] : []);
    const hasDepleted = [p10, p25, p50, p75, p90].some(
      (arr) => Array.isArray(arr) && arr.some((v) => v !== null && v !== undefined && Number(v) <= 0)
    );
    const hasClampedFloor =
      hasDepleted ||
      accumRawSeries.some(
        (arr) =>
          Array.isArray(arr) &&
          arr.some(
            (v) => v !== null && v !== undefined && Number(v) > 0 && Number(v) < LOG_FLOOR
          )
      );
    const { dropY, toBandPlotY, toLinePlotY, toAxisEnvelopeY, toHover } = createConeSeriesMappers(
      isLog,
      LOG_FLOOR
    );

    const xVals = years.map((y) => Number(y));
    const y50 = toLinePlotY(p50);
    const yTarget = hasTargetFi ? toLinePlotY(targetSeriesRaw) : [];
    const allAxisVals = toAxisEnvelopeY(
      [].concat(
        p10,
        p50,
        p90,
        hasTargetFi ? targetSeriesRaw : [],
        hasWiAcc ? wiAccP50 : []
      )
    );
    const minPlot = allAxisVals.length ? Math.min(...allAxisVals) : LOG_FLOOR;
    const maxPlot = allAxisVals.length ? Math.max(...allAxisVals) : 1000000;

    const traces = [
      ...buildPercentileFanBandTraces({
        xVals,
        p10,
        p25,
        p75,
        p90,
        wc,
        toBandPlotY,
        toHover,
      }),
      {
        type: "scatter",
        mode: "lines",
        name: "50th pct (median portfolio)",
        x: xVals,
        y: y50,
        line: { color: wc.p50_median, width: Number(cd.median_line_width || 3.0) },
        customdata: toHover(p50),
        hovertemplate: "50th pct (median): %{customdata}<extra></extra>",
      },
    ];

    if (hasWiAcc) {
      traces.push({
        type: "scatter",
        mode: "lines",
        name: "What-If Median",
        x: wiAccYears.map((y) => Number(y)),
        y: toLinePlotY(wiAccP50),
        line: { color: wc.what_if_line || wc.optimal_plan, width: 2.6, dash: "dashdot" },
        customdata: toHover(wiAccP50),
        hovertemplate: "What-If 50th pct: %{customdata}<extra></extra>",
      });
    }

    if (hasTargetFi) {
      const swrPct = cone.swr_target_pct ?? acc?.time_to_fi?.swr_target_pct;
      const annSpend = cone.annual_spending ?? acc?.time_to_fi?.annual_spending;
      const formulaPart =
        annSpend > 0 && swrPct > 0
          ? ` (${fmtCurrency(annSpend)}/yr ÷ ${Number(swrPct).toFixed(
              Number(swrPct) % 1 === 0 ? 0 : 1
            )}%)`
          : "";
      traces.push({
        type: "scatter",
        mode: "lines",
        name: `Target FI: ${fmtCompactCurrency(targetFiNum)}${formulaPart}`,
        x: xVals,
        y: yTarget,
        line: { color: wc.target_fi_line || wc.shock_median, width: 2.2, dash: "dash" },
        customdata: toHover(targetSeriesRaw),
        hovertemplate: `${isNom ? "Target FI (nominal)" : "Target FI"}: %{customdata}<extra></extra>`,
      });
    }

    const accumConeTitleEl = document.getElementById("accum-cone-title");
    if (accumConeTitleEl) {
      accumConeTitleEl.textContent = `Accumulation Projection Cone (${
        isNom ? "Future Nominal $" : "Today's Real $"
      })`;
    }

    const yaxisCfg = isLog
      ? buildCleanLogCurrencyAxis(minPlot, maxPlot, {
          hasDepleted,
          hasClampedFloor,
          floorDollars: LOG_FLOOR,
        })
      : {
          type: "linear",
          tickprefix: "$",
          gridcolor: wc.grid_color,
          zeroline: true,
          range: [0, Math.max(1, maxPlot * 1.08)],
        };

    const solvedPlan =
      state?.widgets?.lifecycle_telemetry?.solved_retirement_plan ||
      state?.solved_retirement_plan ||
      null;
    const shapes = [];
    const annotations = [];
    if (solvedPlan && solvedPlan.active && xVals.length > 0) {
      const minChartYr = xVals[0];
      const maxChartYr = xVals[xVals.length - 1];
      const xMid = (minChartYr + maxChartYr) / 2;
      const lineColor = wc.optimal_plan || wc.p50_median;
      let markerYr = null;
      let labelText = "";
      if (solvedPlan.mode === "solve_age" && Number(solvedPlan.solved_years_to_retirement || 0) > 0) {
        markerYr = Number(solvedPlan.solved_retirement_year);
        labelText = `Solved Retirement: Age ${solvedPlan.solved_retirement_age} (${markerYr})`;
      } else if (solvedPlan.mode === "solve_spend") {
        markerYr = Number(solvedPlan.retirement_year);
        const achSpend = isNom
          ? Number(
              solvedPlan.nominal_solved_annual_spending ?? solvedPlan.solved_annual_spending ?? 0
            )
          : Number(solvedPlan.solved_annual_spending ?? 0);
        labelText = `Age ${solvedPlan.retirement_age} Achievable: ${fmtCurrency(achSpend)}/yr`;
      }
      if (
        markerYr !== null &&
        Number.isFinite(markerYr) &&
        markerYr >= minChartYr &&
        markerYr <= maxChartYr
      ) {
        shapes.push({
          type: "line",
          x0: markerYr,
          x1: markerYr,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: lineColor, width: 1.8, dash: "dash" },
        });
        annotations.push({
          x: markerYr,
          y: 0.96,
          yref: "paper",
          text: escapePlotlyText(labelText),
          showarrow: false,
          xanchor: markerYr > xMid ? "right" : "left",
          xshift: markerYr > xMid ? -6 : 6,
          font: { size: tickSize, color: sem.text_main || lineColor },
          bgcolor: WC.rgba(sem.surface, 0.86),
          bordercolor: lineColor,
          borderwidth: 1,
          borderpad: 3,
        });
      }
    }

    const layout = {
      margin: {
        l:
          isLog && hasDepleted
            ? isCompact
              ? 82
              : 104
            : isLog && hasClampedFloor
            ? isCompact
              ? 56
              : 68
            : isCompact
            ? 48
            : 60,
        r: isCompact ? 10 : 18,
        t: isCompact ? 62 : 48,
        b: 34,
      },
      height: isCompact ? 320 : 330,
      paper_bgcolor: wc.paper_bgcolor,
      plot_bgcolor: wc.plot_bgcolor,
      hovermode: "x unified",
      hoverlabel: {
        align: "left",
        font: { size: isCompact ? 11 : 12 },
      },
      showlegend: true,
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: legendSize },
      },
      xaxis: {
        gridcolor: wc.grid_subtle || wc.grid_color,
        tickformat: "d",
        tickfont: { size: tickSize },
      },
      yaxis: { ...yaxisCfg, tickfont: { size: tickSize } },
      shapes,
      annotations,
    };

    window.Plotly.react(hostEl, traces, WC.charts.withBrandStamp(layout), {
      responsive: true,
      displayModeBar: false,
    });
  }

  function mountAccumulationHistChart(acc, _state) {
    const hostEl = document.getElementById("accum-fi-hist-chart");
    if (!hostEl) return;
    const noteEl = document.getElementById("accum-fi-hist-note");
    const purgeHost = (el) => {
      if (window.Plotly && typeof window.Plotly.purge === "function") {
        window.Plotly.purge(el);
      }
    };
    const setHistNote = (text) => {
      if (!noteEl) return;
      if (text) {
        noteEl.textContent = text;
        noteEl.hidden = false;
      } else {
        noteEl.textContent = "";
        noteEl.hidden = true;
      }
    };

    const tfi = acc?.time_to_fi;
    const hist = tfi?.crossing_histogram;
    if (!tfi || !hist) {
      purgeHost(hostEl);
      hostEl.innerHTML =
        '<p class="field-hint">Add account balances to view your Years-to-FI distribution.</p>';
      setHistNote("");
      return;
    }

    const totalRuns = Number(
      hist.total_runs ?? (Number(hist.reached_count ?? 0) + Number(hist.not_reached_count ?? 0) || 250)
    );
    const targetFiNum = Number(tfi.target_fi_number ?? 0);

    const histTitleEl = document.getElementById("accum-hist-title");
    if (targetFiNum <= 0) {
      if (histTitleEl) {
        histTitleEl.textContent = "Years to Reach FI";
      }
      purgeHost(hostEl);
      hostEl.innerHTML =
        '<p class="field-hint">Enter yearly spending in Settings or add expense transactions to view your Years-to-FI distribution.</p>';
      setHistNote("");
      return;
    }
    if (tfi.already_fi) {
      if (histTitleEl) {
        histTitleEl.textContent = "Years to Reach FI (100.0% at FI today)";
      }
      purgeHost(hostEl);
      hostEl.innerHTML = `
        <div class="accum-already-fi-state" data-already-fi="true">
          <strong>Already at FI (0 yrs)</strong>
          <p class="field-hint">
            Your current liquid net worth already meets or exceeds your Target FI of ${fmtCurrency(
              targetFiNum
            )} (${totalRuns} of ${totalRuns} runs at FI in Year 0).
          </p>
        </div>
      `;
      setHistNote("");
      return;
    }

    if (!window.Plotly || typeof window.Plotly.react !== "function") return;

    const cfg = WC.viz();
    const sem = cfg.semantic || {};
    const wc = cfg.wealth_cone || {};
    const cd = cfg.charts || {};
    const compactBp = Number(cd.compact_breakpoint_px || 520);
    const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < compactBp;
    const tickSize = isCompact ? Number(cd.font_size_compact || 10) : Number(cd.font_size_desktop || 11);
    const legendSize = isCompact
      ? Number(cd.legend_font_size_compact || 9.5)
      : Number(cd.legend_font_size_desktop || 11);
    const barAlpha = Number(cd.bar_alpha ?? 0.78);

    const histYears = Array.isArray(hist.years) ? hist.years.map(Number) : [];
    const histCounts = Array.isArray(hist.counts) ? hist.counts.map(Number) : [];
    const reachedCount = Number(hist.reached_count ?? 0);
    const notReachedCount = Number(hist.not_reached_count ?? 0);
    const maxSimYears = Number(hist.max_sim_years ?? tfi.max_sim_years ?? 45);
    const notReachedPct = ((notReachedCount / Math.max(1, totalRuns)) * 100).toFixed(1);
    const p10 = tfi.p10_years_to_fi;
    const p50 = tfi.median_years_to_fi;
    const p90 = tfi.p90_years_to_fi;

    const traces = [];
    const shapes = [];
    let tickvals = [];
    let ticktext = [];
    let xRange = [0, 2];

    if (histYears.length > 0 && reachedCount > 0) {
      const minYr = Math.min(...histYears);
      const maxYr = Math.max(...histYears);
      const span = Math.max(1, maxYr - minYr);

      traces.push({
        type: "bar",
        name: `Reached FI (${reachedCount} runs)`,
        x: histYears,
        y: histCounts,
        width: 0.78,
        marker: {
          color: WC.rgba(wc.hist_bar_fill || wc.optimal_plan, barAlpha),
          line: { color: wc.hist_bar_fill || wc.optimal_plan, width: 1 },
        },
        hovertemplate: "Year %{x}: %{y} runs<extra></extra>",
      });

      const step = span <= 6 ? 1 : span <= 14 ? 2 : span <= 30 ? 5 : 10;
      for (let yr = minYr; yr <= maxYr; yr += step) {
        tickvals.push(yr);
      }
      if (tickvals.length === 0 || maxYr - tickvals[tickvals.length - 1] >= step * 0.5) {
        if (!tickvals.includes(maxYr)) tickvals.push(maxYr);
      }

      if (notReachedCount > 0) {
        const gap = Math.min(4, Math.max(2, Math.round(span * 0.12)));
        const notReachedX = maxYr + gap;
        const dividerX = maxYr + gap / 2;
        shapes.push({
          type: "line",
          x0: dividerX,
          x1: dividerX,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: wc.zero_line_color || wc.grid_color, width: 1.5, dash: "dot" },
        });
        traces.push({
          type: "bar",
          name: `Not reached (>${maxSimYears} yrs: ${notReachedCount})`,
          x: [notReachedX],
          y: [notReachedCount],
          width: 0.9,
          marker: {
            color: WC.rgba(wc.hist_not_reached_fill || wc.shock_median, barAlpha),
            line: { color: wc.hist_not_reached_fill || wc.shock_median, width: 1 },
          },
          text: [`${notReachedCount} (${Math.round(Number(notReachedPct))}%)`],
          textposition: "auto",
          hovertemplate: `Not reached (>${maxSimYears} yrs): %{y} runs (${notReachedPct}%)<extra></extra>`,
        });
        tickvals = tickvals.filter((tv) => notReachedX - tv >= 1.5);
        ticktext = tickvals.map((tv) => String(tv));
        tickvals.push(notReachedX);
        ticktext.push(`>${maxSimYears}y`);
        const padX = span === 0 ? 1.5 : 0.8;
        xRange = [minYr - padX, notReachedX + 0.9];
      } else {
        ticktext = tickvals.map((tv) => String(tv));
        const padX = span === 0 ? 1.5 : 0.8;
        xRange = [minYr - padX, maxYr + padX];
      }
    } else if (notReachedCount > 0) {
      traces.push({
        type: "bar",
        name: `Not reached (>${maxSimYears} yrs: ${notReachedCount})`,
        x: [1],
        y: [notReachedCount],
        width: 0.65,
        marker: {
          color: WC.rgba(wc.hist_not_reached_fill || wc.shock_median, barAlpha),
          line: { color: wc.hist_not_reached_fill || wc.shock_median, width: 1 },
        },
        text: [`${notReachedCount} (${Math.round(Number(notReachedPct))}%)`],
        textposition: "auto",
        hovertemplate: `Not reached (>${maxSimYears} yrs): %{y} runs (${notReachedPct}%)<extra></extra>`,
      });
      tickvals = [1];
      ticktext = [`Not reached (>${maxSimYears} yrs)`];
      xRange = [0, 2];
    }

    const maxBarY = Math.max(1, ...histCounts, notReachedCount);
    const yLineMax = maxBarY * 1.06;
    const fmtYr = (v) => (Number(v) % 1 === 0 ? String(Number(v)) : Number(v).toFixed(1));

    [
      {
        val: p10,
        prefix: "10th pct (fast)",
        color: wc.hist_p10_line || wc.optimal_plan,
        dash: "dot",
        width: 2.0,
      },
      {
        val: p50,
        prefix: "Median (50th pct)",
        color: wc.hist_p50_line || wc.p50_median,
        dash: "dash",
        width: 2.5,
      },
      {
        val: p90,
        prefix: "90th pct (slow)",
        color: wc.hist_p90_line || wc.p10_line,
        dash: "dot",
        width: 2.0,
      },
    ].forEach((m) => {
      if (m.val !== null && m.val !== undefined && Number.isFinite(Number(m.val)) && Number(m.val) <= maxSimYears) {
        const label = `${m.prefix}: Yr ${fmtYr(m.val)}`;
        traces.push({
          type: "scatter",
          mode: "lines",
          name: label,
          x: [Number(m.val), Number(m.val)],
          y: [0, yLineMax],
          line: { color: m.color, width: m.width, dash: m.dash },
          hovertemplate: `${label}<extra></extra>`,
        });
      }
    });

    if (reachedCount === 0) {
      setHistNote(
        `0 of ${totalRuns} runs reached Target FI within ${maxSimYears} years; 10th, 50th, and 90th pct exceed ${maxSimYears} yrs.`
      );
    } else if (p50 === null || p50 === undefined) {
      setHistNote(
        `Median (50th pct) and 90th pct exceed ${maxSimYears} yrs (${notReachedCount} of ${totalRuns} runs, ${notReachedPct}% did not reach FI within ${maxSimYears} yrs).`
      );
    } else if (p90 === null || p90 === undefined) {
      setHistNote(
        `90th pct (slow market) exceeds ${maxSimYears} yrs (${notReachedCount} of ${totalRuns} runs, ${notReachedPct}% did not reach FI within ${maxSimYears} yrs).`
      );
    } else {
      setHistNote("");
    }

    if (histTitleEl) {
      histTitleEl.textContent = `Years to Reach FI (${fmtPct(
        tfi.prob_fi_within_45y_pct,
        1
      )} within ${maxSimYears} yrs)`;
    }

    const layout = {
      barmode: "overlay",
      height: isCompact ? 320 : 330,
      margin: {
        l: isCompact ? 42 : 52,
        r: isCompact ? 10 : 16,
        t: isCompact ? 64 : 50,
        b: 44,
      },
      paper_bgcolor: wc.paper_bgcolor,
      plot_bgcolor: wc.plot_bgcolor,
      showlegend: true,
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: legendSize },
      },
      xaxis: {
        tickmode: "array",
        tickvals,
        ticktext,
        range: xRange,
        gridcolor: wc.grid_subtle || wc.grid_color,
        tickfont: { size: tickSize },
        title: { text: "Years to FI", font: { size: tickSize } },
      },
      yaxis: {
        range: [0, maxBarY * 1.18],
        zeroline: true,
        gridcolor: wc.grid_color,
        tickfont: { size: tickSize },
        title: { text: isCompact ? "" : "Runs", font: { size: tickSize } },
      },
      shapes,
      annotations: [],
    };

    window.Plotly.react(hostEl, traces, WC.charts.withBrandStamp(layout), {
      responsive: true,
      displayModeBar: false,
    });
  }

  function linkMosaicAxes(chartEls) {
    const valid = chartEls.filter(Boolean);
    valid.forEach((el) => {
      if (typeof el.removeAllListeners === "function") {
        el.removeAllListeners("plotly_relayout");
      }
      if (typeof el.on !== "function") return;
      el.on("plotly_relayout", (ev) => {
        if (S.MOSAIC_RELINK_GUARD || !ev) return;
        let update = null;
        if (ev["xaxis.autorange"] === true) {
          update = { "xaxis.autorange": true };
        } else if (
          ev["xaxis.range[0]"] !== undefined &&
          ev["xaxis.range[1]"] !== undefined
        ) {
          update = { "xaxis.range": [ev["xaxis.range[0]"], ev["xaxis.range[1]"]] };
        } else if (Array.isArray(ev["xaxis.range"]) && ev["xaxis.range"].length === 2) {
          update = { "xaxis.range": ev["xaxis.range"] };
        }
        if (!update) return;
        const peers = valid.filter((p) => p !== el);
        if (peers.length === 0) return;
        S.MOSAIC_RELINK_GUARD = true;
        Promise.all(peers.map((peer) => window.Plotly.relayout(peer, update)))
          .catch(() => {})
          .finally(() => {
            S.MOSAIC_RELINK_GUARD = false;
          });
      });
      if (typeof el.setAttribute === "function") {
        el.setAttribute("data-mosaic-linked", "1");
      } else if (el.dataset) {
        el.dataset.mosaicLinked = "1";
      }
    });
  }

  function mountDecumulationMosaicCharts(dec, state) {
    const coneEl = document.getElementById("decum-cone-chart");
    const spendingEl = document.getElementById("decum-spending-chart");
    const bucketsEl = document.getElementById("decum-buckets-chart");
    const cashflowsEl = document.getElementById("decum-cashflows-chart");
    if (!coneEl || !spendingEl || !bucketsEl || !cashflowsEl) return;

    const view = P.getActiveDecumulationView(dec, state);
    const retCone = view.cone || {};
    const coneYears = retCone.years || [];
    const traj = view.trajectory || [];
    const naiveTraj = view.naiveTrajectory || [];

    if (coneYears.length === 0 || !(retCone.p50 || []).length) {
      coneEl.innerHTML =
        '<p class="field-hint">Add account balances to view your projected portfolio cone.</p>';
      spendingEl.innerHTML = "";
      bucketsEl.innerHTML = "";
      cashflowsEl.innerHTML = "";
      return;
    }
    if (!window.Plotly || typeof window.Plotly.react !== "function") return;

    const cfg = WC.viz();
    const sem = cfg.semantic || {};
    const wc = cfg.wealth_cone || {};
    const tb = cfg.tax_buckets || {};
    const cf = cfg.cash_flow || {};
    const cd = cfg.charts || {};
    const compactBp = Number(cd.compact_breakpoint_px || 520);
    const isCompact = (coneEl.clientWidth || window.innerWidth || 800) < compactBp;
    const tickSize = isCompact ? Number(cd.font_size_compact || 10) : Number(cd.font_size_desktop || 11);
    const legendSize = isCompact
      ? Number(cd.legend_font_size_compact || 9.5)
      : Number(cd.legend_font_size_desktop || 11);

    const isLog = S.PROJECTIONS_CHART_SCALE === "log";
    const coneStartYr = Number(coneYears[0]);
    const modeLabel = view.isNominal ? "Future Nominal $" : "Today's Real $";
    const isNaiveCone = S.CONE_TAX_MODE === "naive";
    const naiveConeObj = view.naiveCone || {};
    const startBal = Number(
      (retCone.p50 || [])[0] ?? (naiveConeObj.p50 || [])[0] ?? 0
    );
    const LOG_FLOOR =
      typeof resolveLogFloorDollars === "function"
        ? resolveLogFloorDollars(startBal, wc.survival_floor_dollars)
        : Number(wc.survival_floor_dollars || 1000);

    const { dropY, toBandPlotY, toLinePlotY, toAxisEnvelopeY, toHover } = createConeSeriesMappers(
      isLog,
      LOG_FLOOR
    );

    // Panel 1: Portfolio Projection Cone & Tax Scenario
    const activeCone =
      isNaiveCone && Array.isArray(naiveConeObj.years) && naiveConeObj.years.length > 0
        ? naiveConeObj
        : retCone;
    const activeConeYears =
      Array.isArray(activeCone.years) && activeCone.years.length > 0
        ? activeCone.years
        : coneYears;

    const p10Raw = activeCone.p10 || [];
    const p25Raw =
      activeCone.p25 && activeCone.p25.length === activeConeYears.length
        ? activeCone.p25
        : p10Raw;
    const p50Raw = activeCone.p50 || [];
    const p75Raw =
      activeCone.p75 && activeCone.p75.length === activeConeYears.length
        ? activeCone.p75
        : activeCone.p90 || [];
    const p90Raw = activeCone.p90 || [];

    const optRetSteps = traj.filter((t) => Number(t.year) >= coneStartYr);
    const naiveRetSteps = naiveTraj.filter((t) => Number(t.year) >= coneStartYr);
    const optXFallback = [coneStartYr].concat(optRetSteps.map((t) => Number(t.year) + 1));
    const optTotalFallback = [startBal].concat(
      optRetSteps.map((t) => Number(t.total_bal || 0))
    );
    const startAfterTax =
      optRetSteps.length > 0 && optRetSteps[0].after_tax_bal !== undefined
        ? Number(optRetSteps[0].after_tax_bal || 0)
        : startBal;
    const optAfterTaxFallback = [startAfterTax].concat(
      optRetSteps.map((t) => Number(t.after_tax_bal ?? t.total_bal ?? 0))
    );
    const startNaiveAfterTax =
      naiveRetSteps.length > 0 && naiveRetSteps[0].after_tax_bal !== undefined
        ? Number(naiveRetSteps[0].after_tax_bal || 0)
        : startBal;
    const naiveAfterTaxFallback = [startNaiveAfterTax].concat(
      naiveRetSteps.map((t) => Number(t.after_tax_bal ?? t.total_bal ?? 0))
    );
    const naiveXFallback = [coneStartYr].concat(naiveRetSteps.map((t) => Number(t.year) + 1));
    const naiveValsFallback = [startBal].concat(
      naiveRetSteps.map((t) => Number(t.total_bal || 0))
    );

    const optConeP50 = Array.isArray(retCone.p50) ? retCone.p50 : [];
    const xOptLine =
      optConeP50.length === coneYears.length
        ? coneYears.map((y) => Number(y))
        : optXFallback;
    const optLineVals =
      optConeP50.length === coneYears.length ? optConeP50 : optTotalFallback;

    const naiveConeYears = Array.isArray(naiveConeObj.years) ? naiveConeObj.years : coneYears;
    const hasNaiveConeP50 =
      view.hasNaiveCone &&
      Array.isArray(naiveConeObj.p50) &&
      naiveConeObj.p50.length === naiveConeYears.length &&
      naiveConeObj.p50.length > 0;
    const xNaiveLine = hasNaiveConeP50
      ? naiveConeYears.map((y) => Number(y))
      : naiveXFallback;
    const naiveLineVals = hasNaiveConeP50 ? naiveConeObj.p50 : naiveValsFallback;

    let xAfterTaxLine = optXFallback;
    let activeAfterTaxVals = optAfterTaxFallback;
    if (
      !isNaiveCone &&
      Array.isArray(retCone.after_tax_p50) &&
      retCone.after_tax_p50.length === coneYears.length
    ) {
      xAfterTaxLine = coneYears.map((y) => Number(y));
      activeAfterTaxVals = retCone.after_tax_p50;
    } else if (
      isNaiveCone &&
      view.hasNaiveCone &&
      Array.isArray(naiveConeObj.after_tax_p50) &&
      naiveConeObj.after_tax_p50.length === naiveConeYears.length &&
      naiveConeObj.after_tax_p50.length > 0
    ) {
      xAfterTaxLine = naiveConeYears.map((y) => Number(y));
      activeAfterTaxVals = naiveConeObj.after_tax_p50;
    } else if (isNaiveCone && naiveRetSteps.length > 0) {
      xAfterTaxLine = naiveXFallback;
      activeAfterTaxVals = naiveAfterTaxFallback;
    }

    const sorrList = (view.sorr && view.sorr.scenarios) || [];
    const activeSorr =
      S.SORR_SHOCK_ID !== "none"
        ? sorrList.find((sc) => sc.id === S.SORR_SHOCK_ID) || null
        : null;
    const sorrYears = activeSorr ? activeSorr.years || coneYears : [];
    const sorrP50Vals = activeSorr ? activeSorr.p50 || [] : [];
    const sorrP10Vals = activeSorr ? activeSorr.p10 || [] : [];

    const optAfterTaxEnv =
      Array.isArray(retCone.after_tax_p50) &&
      retCone.after_tax_p50.length === coneYears.length
        ? retCone.after_tax_p50
        : optAfterTaxFallback;
    const naiveAfterTaxEnv =
      view.hasNaiveCone &&
      Array.isArray(naiveConeObj.after_tax_p50) &&
      naiveConeObj.after_tax_p50.length === naiveConeYears.length &&
      naiveConeObj.after_tax_p50.length > 0
        ? naiveConeObj.after_tax_p50
        : naiveRetSteps.length > 0
        ? naiveAfterTaxFallback
        : [];
    const sharedEnvelopeRaw = [
      retCone.p10 || [],
      retCone.p25 || [],
      retCone.p50 || [],
      retCone.p75 || [],
      retCone.p90 || [],
      optLineVals,
      optAfterTaxEnv,
      naiveLineVals,
      naiveAfterTaxEnv,
    ]
      .concat(
        view.hasNaiveCone
          ? [
              naiveConeObj.p10 || [],
              naiveConeObj.p25 || [],
              naiveConeObj.p50 || [],
              naiveConeObj.p75 || [],
              naiveConeObj.p90 || [],
            ]
          : []
      )
      .concat(activeSorr ? [sorrP50Vals, sorrP10Vals] : []);
    const wiDecSlice =
      WC.state.whatIfResult?.what_if?.[view.isNominal ? "nominal" : "real"]?.decumulation || null;
    const wiDecSeries = wiDecSlice
      ? isNaiveCone
        ? wiDecSlice.naive_p50?.length
          ? wiDecSlice.naive_p50
          : wiDecSlice.traj_naive_total || []
        : wiDecSlice.optimal_p50?.length
        ? wiDecSlice.optimal_p50
        : wiDecSlice.traj_optimal_total || []
      : [];
    const wiDecYears = wiDecSlice
      ? isNaiveCone
        ? wiDecSlice.naive_p50?.length
          ? wiDecSlice.naive_years || []
          : wiDecSlice.traj_years || []
        : wiDecSlice.optimal_p50?.length
        ? wiDecSlice.years || []
        : wiDecSlice.traj_years || []
      : [];
    const hasWiDec = wiDecYears.length > 0 && wiDecSeries.length === wiDecYears.length;
    if (hasWiDec) {
      sharedEnvelopeRaw.push(wiDecSeries);
    }
    const optHasFailures = Number(retCone.failure_count || 0) > 0;
    const naiveHasFailures = view.hasNaiveCone && Number(naiveConeObj.failure_count || 0) > 0;
    if (optHasFailures) {
      sharedEnvelopeRaw.push(retCone.failure_min || [], retCone.failure_max || []);
    }
    if (naiveHasFailures) {
      sharedEnvelopeRaw.push(naiveConeObj.failure_min || [], naiveConeObj.failure_max || []);
    }

    const hasDepleted =
      optHasFailures ||
      naiveHasFailures ||
      sharedEnvelopeRaw.some(
        (arr) => Array.isArray(arr) && arr.some((v) => v !== null && v !== undefined && Number(v) <= 0)
      );
    const hasClampedFloor =
      hasDepleted ||
      sharedEnvelopeRaw.some(
        (arr) =>
          Array.isArray(arr) &&
          arr.some(
            (v) => v !== null && v !== undefined && Number(v) > 0 && Number(v) < LOG_FLOOR
          )
      );

    const xCone = activeConeYears.map((y) => Number(y));

    const allPanel1AxisVals = sharedEnvelopeRaw.reduce(
      (accArr, arr) =>
        Array.isArray(arr) && arr.length ? accArr.concat(toAxisEnvelopeY(arr)) : accArr,
      []
    );
    const minPlot = allPanel1AxisVals.length ? Math.min(...allPanel1AxisVals) : LOG_FLOOR;
    const maxPlot = allPanel1AxisVals.length ? Math.max(...allPanel1AxisVals) : 1000000;

    const coneTraces = [
      ...buildDecumFailureOverlayTraces({
        xVals: xCone,
        activeCone,
        wc,
        isLog,
        dropY,
        toBandPlotY,
        toHover,
      }),
      ...buildPercentileFanBandTraces({
        xVals: xCone,
        p10: p10Raw,
        p25: p25Raw,
        p75: p75Raw,
        p90: p90Raw,
        wc,
        toBandPlotY,
        toHover,
        p10HoverPrefix: "10th pct (poor market)",
      }),
    ];

    if (optLineVals.length > 0) {
      coneTraces.push({
        type: "scatter",
        mode: "lines",
        name: "Modeled Conversion Plan",
        x: xOptLine,
        y: toLinePlotY(optLineVals),
        line: isNaiveCone
          ? { color: wc.optimal_plan, width: 2.0, dash: "dash" }
          : { color: wc.optimal_plan, width: Number(cd.primary_line_width || 2.8) },
        customdata: toHover(optLineVals),
        hovertemplate: "Modeled Conversion Plan (50th pct): %{customdata}<extra></extra>",
      });
    }
    if (
      optRetSteps.length > 0 ||
      (Array.isArray(retCone.after_tax_p50) && retCone.after_tax_p50.length > 0)
    ) {
      coneTraces.push({
        type: "scatter",
        mode: "lines",
        name: "After-Tax Heir Wealth",
        x: xAfterTaxLine,
        y: toLinePlotY(activeAfterTaxVals),
        line: { color: wc.after_tax_wealth, width: 2.0, dash: "dot" },
        customdata: toHover(activeAfterTaxVals),
        hovertemplate: "After-tax heir wealth (50th pct): %{customdata}<extra></extra>",
      });
    }
    if (hasNaiveConeP50 || naiveRetSteps.length > 0) {
      coneTraces.push({
        type: "scatter",
        mode: "lines",
        name: "No-Conversion Baseline",
        x: xNaiveLine,
        y: toLinePlotY(naiveLineVals),
        line: isNaiveCone
          ? { color: wc.naive_plan, width: Number(cd.primary_line_width || 2.8) }
          : { color: wc.naive_plan, width: Number(cd.secondary_line_width || 1.8), dash: "dash" },
        customdata: toHover(naiveLineVals),
        hovertemplate: "No-Conversion Baseline (50th pct): %{customdata}<extra></extra>",
      });
    }
    if (hasWiDec) {
      coneTraces.push({
        type: "scatter",
        mode: "lines",
        name: "What-If Plan",
        x: wiDecYears.map((y) => Number(y)),
        y: toLinePlotY(wiDecSeries),
        line: { color: wc.what_if_line || wc.optimal_plan, width: 2.6, dash: "dashdot" },
        customdata: toHover(wiDecSeries),
        hovertemplate: "What-If Plan (50th pct): %{customdata}<extra></extra>",
      });
    }
    if (activeSorr) {
      const sYearsNum = sorrYears.map((y) => Number(y));
      coneTraces.push(
        {
          type: "scatter",
          mode: "lines",
          name: `${escapePlotlyText(activeSorr.short_label)} (median)`,
          x: sYearsNum,
          y: toLinePlotY(sorrP50Vals),
          line: { color: wc.shock_median, width: 2.4 },
          customdata: toHover(sorrP50Vals),
          hovertemplate: `${escapePlotlyText(activeSorr.short_label)} median: %{customdata}<extra></extra>`,
        },
        {
          type: "scatter",
          mode: "lines",
          name: `${escapePlotlyText(activeSorr.short_label)} (10th pct)`,
          x: sYearsNum,
          y: toLinePlotY(sorrP10Vals),
          line: { color: wc.shock_p10, width: 1.7, dash: "dash" },
          customdata: toHover(sorrP10Vals),
          hovertemplate: `${escapePlotlyText(activeSorr.short_label)} 10th pct: %{customdata}<extra></extra>`,
        }
      );
    }

    if (isLog && hasDepleted) {
      coneTraces.push({
        type: "scatter",
        mode: "lines",
        name:
          LOG_FLOOR === 1000
            ? "$1,000 Survival Floor"
            : `${fmtCurrency(LOG_FLOOR)} Depletion Floor`,
        x: [xCone[0], xCone[xCone.length - 1]],
        y: [LOG_FLOOR, LOG_FLOOR],
        line: { color: wc.survival_floor_line, width: 1.2, dash: "dot" },
        hoverinfo: "skip",
      });
    }

    const isInvestmentsMode = S.SPENDING_CHART_MODE === "investments";
    const trajFirstYr = traj.length > 0 ? Number(traj[0].year) : coneStartYr;
    const coneEndYr =
      coneYears.length > 0 ? Number(coneYears[coneYears.length - 1]) : coneStartYr;
    const decumConeTitleEl = document.getElementById("decum-cone-title");
    if (decumConeTitleEl) {
      decumConeTitleEl.textContent =
        coneStartYr > trajFirstYr && coneEndYr >= coneStartYr
          ? `Portfolio Projection Cone & Tax Scenario — Retirement ${coneStartYr}–${coneEndYr} (${modeLabel})`
          : `Portfolio Projection Cone & Tax Scenario (${modeLabel})`;
    }
    const decumSpendingTitleEl = document.getElementById("decum-spending-title");
    if (decumSpendingTitleEl) {
      decumSpendingTitleEl.textContent = isInvestmentsMode
        ? `Annual Income From Investments (${modeLabel})`
        : `Annual Retirement Spending (${modeLabel})`;
    }
    const decumBucketsTitleEl = document.getElementById("decum-buckets-title");
    if (decumBucketsTitleEl) {
      decumBucketsTitleEl.textContent = "Account Balances Over Time";
    }
    const decumCashflowsTitleEl = document.getElementById("decum-cashflows-title");
    if (decumCashflowsTitleEl) {
      decumCashflowsTitleEl.textContent =
        "Annual Roth Conversions, RMDs & Tax/Healthcare Cost";
    }

    const panel1Yaxis = isLog
      ? buildCleanLogCurrencyAxis(minPlot, maxPlot, {
          hasDepleted,
          hasClampedFloor,
          floorDollars: LOG_FLOOR,
        })
      : {
          type: "linear",
          tickprefix: "$",
          gridcolor: wc.grid_color,
          zeroline: true,
          range: [0, Math.max(1, maxPlot * 1.08)],
        };

    const coneLayout = {
      margin: {
        l:
          isLog && hasDepleted
            ? isCompact
              ? 82
              : 104
            : isLog && hasClampedFloor
            ? isCompact
              ? 56
              : 70
            : isCompact
            ? 50
            : 66,
        r: isCompact ? 10 : 18,
        t: isCompact ? 68 : 48,
        b: 34,
      },
      height: isCompact ? 360 : 390,
      paper_bgcolor: wc.paper_bgcolor,
      plot_bgcolor: wc.plot_bgcolor,
      hovermode: "x unified",
      hoverlabel: {
        align: "left",
        font: { size: isCompact ? 11 : 12 },
      },
      showlegend: true,
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: legendSize },
      },
      xaxis: {
        gridcolor: wc.grid_subtle || wc.grid_color,
        tickformat: "d",
        tickfont: { size: tickSize },
      },
      yaxis: { ...panel1Yaxis, tickfont: { size: tickSize } },
    };

    // Panel 2 (Full-Width): Yearly Retirement Spending & Investment Income Boxplot (retirement years only)
    const spendingYearsRaw =
      Array.isArray(retCone.spending_years) && retCone.spending_years.length > 0
        ? retCone.spending_years
        : coneYears.slice(0, Math.max(1, coneYears.length - 1));
    const spendingYears = spendingYearsRaw.map((y) => Number(y));
    const toNonNegSeries = (arr) => (arr || []).map((v) => Math.max(0, Number(v || 0)));

    const rawP10 = isInvestmentsMode ? retCone.portfolio_income_p10 : retCone.spending_p10;
    const rawP50 = isInvestmentsMode ? retCone.portfolio_income_p50 : retCone.spending_p50;
    const rawP90 = isInvestmentsMode ? retCone.portfolio_income_p90 : retCone.spending_p90;
    const sP10 = toNonNegSeries(rawP10);
    const sP25 = toNonNegSeries(
      (isInvestmentsMode ? retCone.portfolio_income_p25 : retCone.spending_p25) || rawP10
    );
    const sP50 = toNonNegSeries(rawP50);
    const sP75 = toNonNegSeries(
      (isInvestmentsMode ? retCone.portfolio_income_p75 : retCone.spending_p75) || rawP90
    );
    const sP90 = toNonNegSeries(rawP90);
    const sMin = toNonNegSeries(
      (isInvestmentsMode ? retCone.portfolio_income_min : retCone.spending_min) || rawP10
    );
    const sMax = toNonNegSeries(
      (isInvestmentsMode ? retCone.portfolio_income_max : retCone.spending_max) || rawP90
    );

    const boxStride = isCompact && spendingYears.length > 20 ? 2 : 1;
    const boxYears = [];
    const boxP10 = [];
    const boxP25 = [];
    const boxP50 = [];
    const boxP75 = [];
    const boxP90 = [];
    for (let idx = 0; idx < spendingYears.length; idx += boxStride) {
      boxYears.push(spendingYears[idx]);
      boxP10.push(sP10[idx] ?? 0);
      boxP25.push(sP25[idx] ?? 0);
      boxP50.push(sP50[idx] ?? 0);
      boxP75.push(sP75[idx] ?? 0);
      boxP90.push(sP90[idx] ?? 0);
    }

    const spendingTraces = [
      {
        type: "box",
        name: "25th–75th (10th–90th Whiskers)",
        x: boxYears,
        lowerfence: boxP10,
        q1: boxP25,
        median: boxP50,
        q3: boxP75,
        upperfence: boxP90,
        whiskerwidth: 0.55,
        boxpoints: false,
        fillcolor: WC.rgba(wc.band_inner_fill, wc.band_inner_alpha ?? 0.46),
        line: { color: wc.p50_median, width: 1.4 },
        hoverinfo: "skip",
      },
    ];

    const yearIdxMap = new Map(spendingYears.map((yr, idx) => [yr, idx]));
    const optRetYears =
      optRetSteps.length > 0 ? optRetSteps.map((t) => Number(t.year)) : spendingYears;
    const optSeries =
      sP50.length === optRetYears.length
        ? sP50.map((v) => Math.max(0, Number(v || 0)))
        : optRetSteps.length > 0
        ? optRetSteps.map((t) =>
            Math.max(
              0,
              Number(
                isInvestmentsMode
                  ? t.portfolio_spending_funded ?? 0
                  : t.actual_spend ?? t.target_spend ?? 0
              )
            )
          )
        : sP50;
    const optHoverCustomData = optRetYears.map((yr, i) => {
      const cIdx = yearIdxMap.has(yr) ? yearIdxMap.get(yr) : i;
      const optVal = optSeries[i] ?? 0;
      return [
        fmtCurrency(optVal),
        fmtCurrency(sP50[cIdx] ?? optVal),
        fmtCurrency(sP25[cIdx] ?? optVal),
        fmtCurrency(sP75[cIdx] ?? optVal),
        fmtCurrency(sP10[cIdx] ?? optVal),
        fmtCurrency(sP90[cIdx] ?? optVal),
        fmtCurrency(sMin[cIdx] ?? optVal),
        fmtCurrency(sMax[cIdx] ?? optVal),
      ];
    });
    if (optRetYears.length > 0) {
      spendingTraces.push({
        type: "scatter",
        mode: "lines",
        name: "Modeled Conversion Plan",
        x: optRetYears,
        y: optSeries,
        line: { color: wc.optimal_plan, width: Number(cd.primary_line_width || 2.8) },
        customdata: optHoverCustomData,
        hovertemplate:
          "Modeled Plan: <b>%{customdata[0]}</b><br>" +
          "Median (50th): %{customdata[1]}<br>" +
          "Middle 25th–75th: %{customdata[2]} – %{customdata[3]}<br>" +
          "10th–90th Whiskers: %{customdata[4]} – %{customdata[5]}<br>" +
          "Sample Min / Max: %{customdata[6]} / %{customdata[7]}<extra></extra>",
      });

      const markerYears = [];
      const markerYVals = [];
      const markerHoverLabels = [];
      let anyQcdMarker = false;
      optRetSteps.forEach((t, i) => {
        const events = Array.isArray(t.capex_events) ? t.capex_events : [];
        const hasOutflow = Number(t.capex_outflow || 0) > 0;
        const hasQcd =
          Number(t.qcd_distribution || 0) > 0 || Number(t.qcd_outflow || 0) > 0;
        const hasInflow = Number(t.windfall_inflow || 0) > 0;
        const includeStep = isInvestmentsMode
          ? hasOutflow || hasQcd || hasInflow
          : hasOutflow || hasQcd;
        if (!includeStep) return;
        const filteredEvents = (
          isInvestmentsMode
            ? events
            : events.filter((lbl) => !String(lbl).includes("inflow)"))
        ).slice();
        if (filteredEvents.length === 0 && hasQcd) {
          filteredEvents.push(`Planned QCD (${fmtCurrency(t.qcd_distribution || t.qcd_outflow || 0)})`);
        }
        if (filteredEvents.length === 0) return;
        if (hasQcd) anyQcdMarker = true;
        markerYears.push(Number(t.year));
        markerYVals.push(optSeries[i] ?? 0);
        markerHoverLabels.push(
          filteredEvents.map((lbl) => escapePlotlyText(lbl)).join(" · ")
        );
      });

      if (markerYears.length > 0) {
        const markerTraceName = anyQcdMarker ? "Big Purchases & Planned QCDs" : "Big Purchases";
        spendingTraces.push({
          type: "scatter",
          mode: "markers",
          name: markerTraceName,
          showlegend: true,
          x: markerYears,
          y: markerYVals,
          marker: {
            symbol: "diamond",
            size: isCompact ? 7 : 8.5,
            color: wc.p10_line,
            line: { color: sem.surface, width: 1.2 },
          },
          customdata: markerHoverLabels,
          hovertemplate: `${markerTraceName}: <b>%{customdata}</b><extra></extra>`,
        });
      }
    }

    const spendingPolicy = String(
      retCone.spending_policy || state?.user_profile?.spending_policy || "fixed"
    ).toLowerCase();
    const withdrawalFloorPct = Number(state?.user_profile?.withdrawal_floor ?? 0);
    const floorSeries = Array.isArray(retCone.spending_floor_series)
      ? toNonNegSeries(retCone.spending_floor_series)
      : [];
    if (
      !isInvestmentsMode &&
      spendingPolicy === "dynamic" &&
      withdrawalFloorPct > 0 &&
      floorSeries.length === spendingYears.length &&
      floorSeries.some((v) => v > 0)
    ) {
      spendingTraces.push({
        type: "scatter",
        mode: "lines",
        name: "Spending Floor",
        x: spendingYears,
        y: floorSeries,
        line: {
          color: wc.p10_line,
          width: Number(cd.secondary_line_width || 1.8),
          dash: "dash",
        },
        customdata: floorSeries.map((v) => fmtCurrency(v)),
        hovertemplate: "Spending Floor: %{customdata}<extra></extra>",
      });
    }

    const spendUpperCandidates = []
      .concat(
        sP90,
        optSeries,
        !isInvestmentsMode && spendingPolicy === "dynamic" ? floorSeries : []
      )
      .filter((v) => Number.isFinite(v) && v >= 0);
    const maxUpper =
      spendUpperCandidates.length > 0 ? Math.max(1000, ...spendUpperCandidates) : 10000;

    const spendingLayout = {
      margin: {
        l: isCompact ? 50 : 66,
        r: isCompact ? 10 : 18,
        t: isCompact ? 68 : 48,
        b: 34,
      },
      height: isCompact ? 320 : 360,
      boxgap: 0.22,
      paper_bgcolor: wc.paper_bgcolor,
      plot_bgcolor: wc.plot_bgcolor,
      hovermode: "x unified",
      hoverlabel: {
        align: "left",
        font: { size: isCompact ? 11 : 12 },
      },
      showlegend: true,
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: legendSize },
      },
      xaxis: {
        gridcolor: wc.grid_subtle || wc.grid_color,
        tickformat: "d",
        tickfont: { size: tickSize },
      },
      yaxis: {
        type: "linear",
        rangemode: "tozero",
        tickprefix: "$",
        gridcolor: wc.grid_color,
        zeroline: true,
        range: [0, maxUpper * 1.12],
        tickfont: { size: tickSize },
      },
    };

    // Panel 2: Account Balances Over Time (crisp non-stacked lines — NO stackgroup, NO fill).
    // Unlike Panel 1's filled percentile bands, Panel 2 has plain lines only: on log scale,
    // size the y-axis from strictly positive balances, let a depleting account plunge straight
    // off the bottom edge on the year it hits $0, and emit `null` thereafter (no artificial floor).
    const trajYears = traj.map((t) => Number(t.year));
    const tradSeries = traj.map((t) => Number(t.trad_bal || 0));
    const rothSeries = traj.map((t) => Number(t.roth_bal || 0));
    const taxableSeries = traj.map((t) => Number(t.taxable_bal || 0));
    const benSeries = traj.map((t) => Number(t.ben_trad_bal || 0) + Number(t.ben_roth_bal || 0));
    const liabSeries = traj.map((t) => Math.abs(Math.min(0, Number(t.liability_bal || 0))));
    const nwBuckets = state?.widgets?.net_worth_buckets || {};
    const trackerObj = state?.widgets?.lifecycle_telemetry?.ytd_tax_action_tracker || {};
    const trackerItems = Array.isArray(trackerObj.items) ? trackerObj.items : [];
    const currentCalendarYear = Number(
      trackerObj.year ||
        dec?.two_person_context?.current_year ||
        Number(WC.fmt.todayIsoLocal().slice(0, 4))
    );
    const isYr0CurrentYear =
      trajYears.length > 0 && Number(trajYears[0]) === currentCalendarYear;

    const hasLiabilitiesTrace = liabSeries.some((v) => v > 0.5);
    const hasBeneficiaryTrace =
      (Array.isArray(view.beneficiarySchedules) && view.beneficiarySchedules.length > 0) ||
      benSeries.some((v) => v > 0) ||
      (isYr0CurrentYear && Number(nwBuckets.beneficiary_rmd_withdrawn_ytd || 0) > 0.5) ||
      traj.some(
        (t) => Number(t.ben_total_draw || 0) > 0 || Number(t.ben_roth_draw || 0) > 0
      );
    const activeBucketSeries = [tradSeries, rothSeries, taxableSeries];
    if (hasBeneficiaryTrace) activeBucketSeries.push(benSeries);
    if (hasLiabilitiesTrace) activeBucketSeries.push(liabSeries);
    const positiveBucketVals = activeBucketSeries
      .flat()
      .filter((v) => Number.isFinite(v) && v > 0);
    const bucketsMax = positiveBucketVals.length ? Math.max(...positiveBucketVals) : 1000000;
    const rawMinPositive = positiveBucketVals.length ? Math.min(...positiveBucketVals) : 1000;
    const bucketsAxisMin = Math.max(
      1000,
      Math.min(bucketsMax, Math.max(rawMinPositive, bucketsMax * 0.005))
    );
    const panel2Yaxis = isLog
      ? buildCleanLogCurrencyAxis(bucketsAxisMin, bucketsMax, {
          hasDepleted: false,
          hasClampedFloor: false,
          floorDollars: Math.min(1000, bucketsAxisMin),
        })
      : {
          type: "linear",
          tickprefix: "$",
          gridcolor: wc.grid_color,
          zeroline: true,
        };
    const logDropY =
      isLog && Array.isArray(panel2Yaxis.range)
        ? Math.pow(10, Number(panel2Yaxis.range[0]) - 0.5)
        : bucketsAxisMin * 0.1;
    const toBucketPlotY = (arr) =>
      (arr || []).map((raw, i) => {
        const num = Number(raw || 0);
        if (!isLog) return Math.max(0, num);
        if (num > 0) return num;
        const prev = i > 0 ? Number(arr[i - 1] || 0) : 0;
        return prev > 0 ? logDropY : null;
      });

    const bucketsTraces = [
      {
        type: "scatter",
        mode: "lines",
        name: "Traditional (Pre-Tax)",
        x: trajYears,
        y: toBucketPlotY(tradSeries),
        line: { color: tb.traditional, width: Number(cd.primary_line_width || 2.8) },
        customdata: toHover(tradSeries),
        hovertemplate: "Traditional: %{customdata}<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Roth + HSA (Tax-Free)",
        x: trajYears,
        y: toBucketPlotY(rothSeries),
        line: { color: tb.roth_hsa, width: Number(cd.primary_line_width || 2.8) },
        customdata: toHover(rothSeries),
        hovertemplate: "Roth + HSA: %{customdata}<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Taxable Brokerage",
        x: trajYears,
        y: toBucketPlotY(taxableSeries),
        line: { color: tb.taxable, width: Number(cd.primary_line_width || 2.8) },
        customdata: toHover(taxableSeries),
        hovertemplate: "Taxable Brokerage: %{customdata}<extra></extra>",
      },
    ];
    if (hasBeneficiaryTrace) {
      bucketsTraces.push({
        type: "scatter",
        mode: "lines",
        name: "Beneficiary IRAs",
        x: trajYears,
        y: toBucketPlotY(benSeries),
        line: { color: tb.beneficiary_ira, width: Number(cd.primary_line_width || 2.8) },
        customdata: toHover(benSeries),
        hovertemplate: "Beneficiary IRAs: %{customdata}<extra></extra>",
      });
    }
    if (hasLiabilitiesTrace) {
      bucketsTraces.push({
        type: "scatter",
        mode: "lines",
        name: "Liabilities (Debt)",
        x: trajYears,
        y: toBucketPlotY(liabSeries),
        line: {
          color: tb.liabilities,
          width: Number(cd.secondary_line_width || 1.8),
          dash: "dash",
        },
        customdata: liabSeries.map((v) => (v <= 0.5 ? "$0 (Paid off)" : "-" + fmtCurrency(v))),
        hovertemplate: "Liabilities: %{customdata}<extra></extra>",
      });
    }

    const baseTrajYr = trajYears.length > 0 ? Number(trajYears[0]) : coneStartYr;
    const { hasPartner: hasPartnerMilestone, firstRetYr } =
      P.resolveProjectionRetirementTimeline({
        dec,
        state,
        baseYear: baseTrajYr,
        coneStartYear: coneStartYr,
      });
    const hasPreRetMilestone = trajYears.length > 0 && coneStartYr > baseTrajYr;
    const isStaggeredMilestone =
      hasPartnerMilestone &&
      hasPreRetMilestone &&
      firstRetYr > baseTrajYr &&
      firstRetYr < coneStartYr;
    const milestoneShapes = [];
    const milestoneAnnotations = [];
    if (hasPreRetMilestone) {
      const endTrajYr = Number(trajYears[trajYears.length - 1] ?? coneStartYr);
      const nearRightEdge =
        endTrajYr > baseTrajYr &&
        (coneStartYr - baseTrajYr) / (endTrajYr - baseTrajYr) > 0.72;
      if (isStaggeredMilestone) {
        milestoneShapes.push({
          type: "line",
          x0: firstRetYr,
          x1: firstRetYr,
          y0: 0,
          y1: 1,
          xref: "x",
          yref: "paper",
          line: {
            color: wc.zero_line_color || sem.text_muted,
            width: 1.2,
            dash: "dot",
          },
        });
      }
      milestoneShapes.push({
        type: "line",
        x0: coneStartYr,
        x1: coneStartYr,
        y0: 0,
        y1: 1,
        xref: "x",
        yref: "paper",
        line: {
          color: wc.zero_line_color || sem.text_muted,
          width: 1.5,
          dash: "dash",
        },
      });
      milestoneAnnotations.push({
        x: coneStartYr,
        y: 0.97,
        xref: "x",
        yref: "paper",
        xanchor: nearRightEdge ? "right" : "left",
        yanchor: "top",
        xshift: nearRightEdge ? -5 : 5,
        showarrow: false,
        text: isStaggeredMilestone
          ? `Full Retirement (${coneStartYr})`
          : `Retirement (${coneStartYr})`,
        font: {
          size: Math.max(9, tickSize - 1),
          color: sem.text_muted,
        },
        bgcolor: WC.rgba(sem.surface, 0.86),
      });
    }

    const bucketsLayout = {
      margin: {
        l: isCompact ? 50 : 62,
        r: isCompact ? 10 : 14,
        t: isCompact ? 54 : 44,
        b: 34,
      },
      height: isCompact ? 275 : 295,
      paper_bgcolor: wc.paper_bgcolor,
      plot_bgcolor: wc.plot_bgcolor,
      hovermode: "x unified",
      hoverlabel: {
        align: "left",
        font: { size: isCompact ? 11 : 12 },
      },
      showlegend: true,
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: legendSize },
      },
      xaxis: {
        gridcolor: wc.grid_subtle || wc.grid_color,
        tickformat: "d",
        tickfont: { size: tickSize },
      },
      yaxis: { ...panel2Yaxis, tickfont: { size: tickSize } },
      shapes: milestoneShapes,
      annotations: milestoneAnnotations,
    };

    // Panel 3: Annual Roth Conversions, RMDs & Tax/Healthcare Cost (Year 0 plots full calendar-year totals: Taken YTD + Remaining Modeled)
    const barAlpha = Number(cd.bar_alpha ?? 0.78);
    const sumTrackerByType = (actionType, fieldName = "ytd_amount") =>
      trackerItems
        .filter((it) => it && it.action_type === actionType)
        .reduce((sum, it) => sum + Math.max(0, Number(it[fieldName] || 0)), 0);

    const ytdRothConv = isYr0CurrentYear
      ? Math.max(
          sumTrackerByType("roth_conversion", "ytd_amount"),
          Math.max(0, Number(nwBuckets.roth_converted_ytd || 0))
        )
      : 0;
    const ytdPersCashRmd = isYr0CurrentYear
      ? Math.max(
          sumTrackerByType("rmd", "cash_rmd_ytd"),
          Math.max(
            0,
            Number(nwBuckets.person_1_rmd_withdrawn_ytd || 0) +
              Number(nwBuckets.person_2_rmd_withdrawn_ytd || 0)
          )
        )
      : 0;
    const ytdQcd = isYr0CurrentYear
      ? Math.max(
          sumTrackerByType("qcd", "ytd_amount"),
          Math.max(0, Number(nwBuckets.qcd_ytd || 0))
        )
      : 0;

    const formatYr0FullYearHover = (fullVal, ytdVal, remVal, idx) =>
      idx === 0 && ytdVal > 0.5
        ? `<br>  ${fmtCurrency(fullVal)} full year<br>  (${fmtCurrency(
            ytdVal
          )} taken YTD ·<br>   ${fmtCurrency(remVal)} remaining)`
        : fmtCurrency(fullVal);

    const rothRemSeries = traj.map((t) => Math.max(0, Number(t.actual_conversion || 0)));
    const rothFullSeries = rothRemSeries.map((remVal, idx) =>
      idx === 0 ? remVal + ytdRothConv : remVal
    );
    const persRmdRemSeries = traj.map((t) =>
      Math.max(0, Number((hasBeneficiaryTrace ? t.personal_forced_rmd : t.forced_rmd) || 0))
    );
    const persRmdFullSeries = persRmdRemSeries.map((remVal, idx) =>
      idx === 0 ? remVal + ytdPersCashRmd : remVal
    );

    const cashflowsTraces = [
      {
        type: "bar",
        name: "Roth Conversions",
        x: trajYears,
        y: rothFullSeries,
        marker: { color: WC.rgba(cf.roth_conversion, barAlpha) },
        customdata: rothFullSeries.map((fullVal, idx) =>
          formatYr0FullYearHover(fullVal, ytdRothConv, rothRemSeries[idx] || 0, idx)
        ),
        hovertemplate: "Roth Conversion: %{customdata}<extra></extra>",
      },
      {
        type: "bar",
        name: hasBeneficiaryTrace ? "Personal Required RMDs" : "Required RMDs",
        x: trajYears,
        y: persRmdFullSeries,
        marker: { color: WC.rgba(cf.rmd_withdrawal, barAlpha) },
        customdata: persRmdFullSeries.map((fullVal, idx) =>
          formatYr0FullYearHover(fullVal, ytdPersCashRmd, persRmdRemSeries[idx] || 0, idx)
        ),
        hovertemplate: hasBeneficiaryTrace
          ? "Personal Required RMD: %{customdata}<extra></extra>"
          : "Required RMD: %{customdata}<extra></extra>",
      },
    ];
    if (hasBeneficiaryTrace) {
      const benScheds = Array.isArray(view.beneficiarySchedules) ? view.beneficiarySchedules : [];
      const benMandRemSeries = traj.map((t) => Math.max(0, Number(t.ben_mandatory_rmd || 0)));
      const benExtraRemSeries = traj.map((t) =>
        Math.max(0, Number(t.ben_voluntary_draw || 0) + Number(t.ben_roth_draw || 0))
      );

      let ytdBenMand = 0;
      let ytdBenExtra = 0;
      if (isYr0CurrentYear) {
        if (benScheds.length > 0) {
          const yr0Flows = Array.isArray(traj[0]?.beneficiary_flows)
            ? traj[0].beneficiary_flows
            : [];
          const remMandByAid = new Map(
            yr0Flows.map((bf) => [
              Number(bf.account_id),
              Math.max(0, Number(bf.mandatory_rmd || 0)),
            ])
          );
          benScheds.forEach((sc) => {
            const aid = Number(sc.account_id);
            const cashWithdrawn = Math.max(0, Number(sc.ytd_rmd_withdrawn || 0));
            const eligQcd = Math.max(0, Number(sc.eligible_ytd_qcd_distributed || 0));
            const fullMand = Math.max(0, Number(sc.current_year_mandatory_rmd || 0));
            const remMand = remMandByAid.has(aid)
              ? remMandByAid.get(aid)
              : Array.isArray(sc.rows) &&
                sc.rows.length > 0 &&
                Number(sc.rows[0]?.year) === currentCalendarYear
              ? Math.max(0, Number(sc.rows[0]?.mandatory_rmd || 0))
              : 0;
            const mandCashPart = Math.min(cashWithdrawn, Math.max(0, fullMand - remMand - eligQcd));
            ytdBenMand += mandCashPart;
            ytdBenExtra += Math.max(0, cashWithdrawn - mandCashPart);
          });
        } else {
          ytdBenMand = Math.max(0, Number(nwBuckets.beneficiary_rmd_withdrawn_ytd || 0));
        }
      }

      const benMandFullSeries = benMandRemSeries.map((remVal, idx) =>
        idx === 0 ? remVal + ytdBenMand : remVal
      );
      const benExtraFullSeries = benExtraRemSeries.map((remVal, idx) =>
        idx === 0 ? remVal + ytdBenExtra : remVal
      );

      cashflowsTraces.push(
        {
          type: "bar",
          name: "Beneficiary Required RMDs",
          x: trajYears,
          y: benMandFullSeries,
          marker: { color: WC.rgba(tb.beneficiary_ira || cf.rmd_withdrawal, barAlpha) },
          customdata: benMandFullSeries.map((fullVal, idx) =>
            formatYr0FullYearHover(fullVal, ytdBenMand, benMandRemSeries[idx] || 0, idx)
          ),
          hovertemplate: "Beneficiary Required RMD: %{customdata}<extra></extra>",
        },
        {
          type: "bar",
          name: "Extra Beneficiary Withdrawals",
          x: trajYears,
          y: benExtraFullSeries,
          marker: { color: WC.rgba(cf.beneficiary_draw, barAlpha) },
          customdata: benExtraFullSeries.map((fullVal, idx) => {
            const totalFullDraw = (benMandFullSeries[idx] || 0) + fullVal;
            if (idx === 0 && ytdBenExtra > 0.5) {
              return (
                `<br>  ${fmtCurrency(fullVal)} full year<br>` +
                `  (${fmtCurrency(ytdBenExtra)} taken YTD ·<br>` +
                `   ${fmtCurrency(benExtraRemSeries[idx] || 0)} remaining)<br>` +
                `  Total Draw: ${fmtCurrency(totalFullDraw)}`
              );
            }
            return `${fmtCurrency(fullVal)}<br>  (Total Draw: ${fmtCurrency(totalFullDraw)})`;
          }),
          hovertemplate: "Extra Beneficiary Draw: %{customdata}<extra></extra>",
        }
      );
    }
    const qcdRemSeries = traj.map((t) => Math.max(0, Number(t.qcd_distribution || 0)));
    const qcdFullSeries = qcdRemSeries.map((remVal, idx) =>
      idx === 0 ? remVal + ytdQcd : remVal
    );
    const hasQcdTrace = qcdFullSeries.some((v) => v > 0.5);
    if (hasQcdTrace) {
      cashflowsTraces.push({
        type: "bar",
        name: "QCD (Tax-Free RMD)",
        x: trajYears,
        y: qcdFullSeries,
        marker: { color: WC.rgba(cf.qcd || cf.rmd_withdrawal, barAlpha) },
        customdata: qcdFullSeries.map((fullVal, idx) =>
          formatYr0FullYearHover(fullVal, ytdQcd, qcdRemSeries[idx] || 0, idx)
        ),
        hovertemplate: "QCD (Tax-Free RMD): %{customdata}<extra></extra>",
      });
    }
    cashflowsTraces.push(
      {
        type: "scatter",
        mode: "lines+markers",
        name: "Total Taxes Paid",
        x: trajYears,
        y: traj.map((t) => Number(t.total_tax || 0)),
        line: { color: cf.taxes_paid, width: 2.2 },
        marker: { size: 4, color: cf.taxes_paid },
        hovertemplate: "Total Taxes Paid: $%{y:,.0f}<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines+markers",
        name: "Healthcare + IRMAA (Net)",
        x: trajYears,
        y: traj.map((t) => Number(t.health_cost || 0)),
        line: { color: cf.health_cost, width: 2.0, dash: "dot" },
        marker: { size: 4, color: cf.health_cost },
        hovertemplate: "Net Healthcare + IRMAA: $%{y:,.0f}<extra></extra>",
      }
    );

    const cashflowsLayout = {
      margin: {
        l: isCompact ? 50 : 62,
        r: isCompact ? 10 : 14,
        t: isCompact ? 54 : 44,
        b: 34,
      },
      height: isCompact ? 275 : 295,
      barmode: "group",
      paper_bgcolor: wc.paper_bgcolor,
      plot_bgcolor: wc.plot_bgcolor,
      hovermode: "x unified",
      hoverlabel: {
        align: "left",
        font: { size: isCompact ? 11 : 12 },
      },
      showlegend: true,
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: legendSize },
      },
      xaxis: {
        gridcolor: wc.grid_subtle || wc.grid_color,
        tickformat: "d",
        tickfont: { size: tickSize },
      },
      yaxis: {
        type: "linear",
        tickprefix: "$",
        gridcolor: wc.grid_color,
        zeroline: true,
        tickfont: { size: tickSize },
      },
      shapes: milestoneShapes.map((s) => ({ ...s, line: { ...s.line } })),
      annotations: milestoneAnnotations.map((a) => ({ ...a, font: { ...a.font } })),
    };

    const plotlyCfg = { responsive: true, displayModeBar: false };
    S.MOSAIC_RELINK_GUARD = true;
    Promise.all([
      window.Plotly.react(coneEl, coneTraces, WC.charts.withBrandStamp(coneLayout), plotlyCfg),
      window.Plotly.react(spendingEl, spendingTraces, WC.charts.withBrandStamp(spendingLayout), plotlyCfg),
      window.Plotly.react(bucketsEl, bucketsTraces, WC.charts.withBrandStamp(bucketsLayout), plotlyCfg),
      window.Plotly.react(cashflowsEl, cashflowsTraces, WC.charts.withBrandStamp(cashflowsLayout), plotlyCfg),
    ])
      .catch(() => {})
      .finally(() => {
        S.MOSAIC_RELINK_GUARD = false;
        linkMosaicAxes([coneEl, spendingEl, bucketsEl, cashflowsEl]);
      });
  }

  function mountCharts(state) {
    const payload = P.getEffectiveProjectionsPayload(state);
    if (!payload) return;
    const lc = payload.widgets?.lifecycle_telemetry || {};
    const dec = payload.widgets?.decumulation_tax_projection || {};
    if (
      payload.market_price_freshness?.requires_initial_eod_sync ||
      lc.requires_initial_eod_sync ||
      dec.requires_initial_eod_sync
    ) {
      return;
    }
    const det = lc.stage_detection || {};
    const activeStage = Number(det.active_stage || 1);
    if (activeStage === 1 || activeStage === 2) {
      mountAccumulationConeChart(lc.accumulation_calculators, payload);
      mountAccumulationHistChart(lc.accumulation_calculators, payload);
    }
    mountDecumulationMosaicCharts(dec, payload);
  }

  Object.assign(P, {
    mountAccumulationConeChart,
    mountAccumulationHistChart,
    linkMosaicAxes,
    mountDecumulationMosaicCharts,
    mountCharts,
  });
})();
