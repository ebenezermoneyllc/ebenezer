/**
 * Standalone Static Guide Chart Mounter (`eb_static_guide_charts.js`)
 *
 * Hydrates `[data-guide-chart-id]` figures on static `/guides/<slug>/` pages from JSON
 * data islands (`#static-guide-charts-data` and `#viz-config-data`) with zero inline
 * executable scripts and zero raw hex literals.
 */

(function () {
  "use strict";

  function readJsonScript(id) {
    const el = document.getElementById(id);
    if (!el || !el.textContent) return null;
    try {
      return JSON.parse(el.textContent);
    } catch (_) {
      return null;
    }
  }

  const BRAND_STAMP_NAME = "eb_brand_stamp";
  const BRAND_STAMP_TEXT = "ebenezermoney.com";

  function tokenToRgba(colorStr, alpha) {
    const clean = String(colorStr || "").trim().replace(/^#/, "");
    if (clean.length !== 6) return clean ? String(colorStr) : "";
    const num = Number.parseInt(clean, 16);
    if (!Number.isFinite(num)) return String(colorStr);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function applyStaticBrandStamp(layout, cfg) {
    if (!layout || typeof layout !== "object") return layout;
    const sem = (cfg && cfg.semantic) || {};
    const chartCfg = (cfg && cfg.charts) || {};
    const stampColor = sem.text_muted ? tokenToRgba(sem.text_muted, 0.52) : "";
    const xTitle = layout.xaxis && layout.xaxis.title;
    const hasXTitle = Boolean(
      xTitle && (typeof xTitle === "string" ? xTitle.trim() : String(xTitle.text || "").trim())
    );
    const minBottom = hasXTitle ? 52 : 42;
    const yShift = hasXTitle ? -36 : -24;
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

  function mountStaticGuideCharts() {
    if (!window.Plotly || typeof window.Plotly.react !== "function") return;
    const charts = readJsonScript("static-guide-charts-data");
    if (!charts || typeof charts !== "object") return;
    const cfg = readJsonScript("viz-config-data") || {};
    const coneCfg = cfg.wealth_cone || {};
    const chartCfg = cfg.charts || {};
    const compactBreakpoint = Number(chartCfg.compact_breakpoint_px || 520);
    const compactLegendSize = Number(chartCfg.legend_font_size_compact || 9.5);

    document.querySelectorAll("[data-guide-chart-id]").forEach((hostEl) => {
      const cid = hostEl.getAttribute("data-guide-chart-id");
      const spec = cid ? charts[cid] : null;
      if (!spec || !Array.isArray(spec.data)) return;

      const traces = JSON.parse(JSON.stringify(spec.data));
      const baseLayout = JSON.parse(JSON.stringify(spec.layout || {}));
      const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < compactBreakpoint;
      delete baseLayout.width;
      if (spec.title) delete baseLayout.title;

      const prevMargin = baseLayout.margin || {};
      const layout = {
        ...baseLayout,
        autosize: true,
        paper_bgcolor: baseLayout.paper_bgcolor || coneCfg.paper_bgcolor,
        plot_bgcolor: baseLayout.plot_bgcolor || coneCfg.plot_bgcolor,
        height: Number(baseLayout.height) || (isCompact ? 350 : 390),
        margin: isCompact
          ? {
              l: Math.min(Number(prevMargin.l ?? 52), 54),
              r: Math.min(Number(prevMargin.r ?? 14), 14),
              t: Math.max(Number(prevMargin.t ?? 36), 44),
              b: Math.max(Number(prevMargin.b ?? 40), 42),
            }
          : {
              l: Number(prevMargin.l ?? 60),
              r: Number(prevMargin.r ?? 20),
              t: Number(prevMargin.t ?? 36),
              b: Number(prevMargin.b ?? 44),
            },
      };
      if (layout.legend && isCompact) {
        layout.legend = {
          ...layout.legend,
          orientation: "h",
          x: 0,
          xanchor: "left",
          y: typeof layout.legend.y === "number" && layout.legend.y < 0 ? layout.legend.y : 1.04,
          font: { ...(layout.legend.font || {}), size: compactLegendSize },
        };
      }
      window.Plotly.react(hostEl, traces, applyStaticBrandStamp(layout, cfg), {
        responsive: true,
        displayModeBar: false,
      });
    });
  }

  let resizeTimer = null;
  function scheduleRemount() {
    if (resizeTimer) window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(mountStaticGuideCharts, 140);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountStaticGuideCharts, { once: true });
  } else {
    mountStaticGuideCharts();
  }
  window.addEventListener("resize", scheduleRemount, { passive: true });
})();
