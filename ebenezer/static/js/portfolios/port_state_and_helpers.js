/**
 * Ebenezer Money Portfolios State & Shared Helpers (`portfolios/port_state_and_helpers.js`)
 *
 * Shared client state, active portfolio/sweep/range/view selectors, comparison series
 * normalizers, cache invalidation hooks (`onStateUpdated`, `onProfileSynced`), and
 * sign-aware formatting helpers for `WC.portfolios`.
 *
 * Zero raw hex or hardcoded rgba literals; zero financial math in JavaScript.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before portfolios modules");
  }

  const P = (WC.portfolios = WC.portfolios || {});
  const { initPopovers } = WC.ui;

  const S = (P.state = P.state || {
    ACTIVE_PORTFOLIO_ID: "primary",
    PORTFOLIO_PERF_VIEW: "backtest",
    ACTUAL_RETURNS_SCOPE: "portfolio",
    ACTUAL_RETURNS_RANGE: "max",
    ACTIVE_TIMEFRAME: "max",
    CUSTOM_ZOOM_WINDOW: null,
    PORTFOLIO_CHART_SCALE: "log",
    BACKTEST_WINDOW_DATA: null,
    BACKTEST_FETCH_SEQ: 0,
    BACKTEST_ZOOM_DEBOUNCE_TIMER: null,
    IS_PROGRAMMATIC_RELAYOUT: false,
    LAST_BACKTEST_INVALIDATION_SIG: "",
    LAST_PROFILE_BACKTEST_SIG: "",
    PORTFOLIO_POSITIONS_ACCOUNT_FILTER: "all",
    DRIFT_TABLE_VIEW: "summary",
    TRADE_HISTORY_ACCORDION_OPEN: false,
    TRADE_HISTORY_DATA: null,
    TRADE_HISTORY_LOADING: false,
    TRADE_HISTORY_ERROR: "",
    TRADE_HISTORY_FETCH_SEQ: 0,
    TRADE_HISTORY_SLEEVE_FILTER: "all",
    TRADE_HISTORY_KIND_FILTER: "all",
    STRATEGY_ACCORDION_OPEN: false,
    DRAFT_PORTFOLIO_SLEEVES: [],
    DRAFT_SLEEVES_PORTFOLIO_ID: "",
    IS_STRATEGY_DIRTY: false,
    SELECTED_STRATEGY_OPTION: "",
    STRATEGY_ERROR_MSG: "",
    STRATEGY_STATUS_MSG: "",
    LISTENERS_BOUND: false,
  });

  function getTrackedPortfoliosList(state) {
    return (
      state?.portfolios_comparison ||
      state?.widgets?.portfolio_vs_alternatives?.tracked_portfolios ||
      []
    );
  }

  function getPortfoliosDataMap(state) {
    return (
      state?.portfolios_data ||
      state?.widgets?.portfolio_vs_alternatives?.portfolios_data ||
      {}
    );
  }

  function resolveActivePortfolioId(state) {
    const list = getTrackedPortfoliosList(state);
    const dataMap = getPortfoliosDataMap(state);
    if (
      S.ACTIVE_PORTFOLIO_ID &&
      (list.some((p) => String(p.id) === String(S.ACTIVE_PORTFOLIO_ID)) ||
        Object.prototype.hasOwnProperty.call(dataMap, S.ACTIVE_PORTFOLIO_ID))
    ) {
      return String(S.ACTIVE_PORTFOLIO_ID);
    }
    const primary = list.find((p) => Boolean(p.is_primary)) || list[0];
    if (primary && primary.id) {
      S.ACTIVE_PORTFOLIO_ID = String(primary.id);
      return S.ACTIVE_PORTFOLIO_ID;
    }
    const keys = Object.keys(dataMap);
    if (keys.length > 0) {
      S.ACTIVE_PORTFOLIO_ID = String(keys[0]);
      return S.ACTIVE_PORTFOLIO_ID;
    }
    S.ACTIVE_PORTFOLIO_ID = "primary";
    return S.ACTIVE_PORTFOLIO_ID;
  }

  function getActivePortfolioData(state) {
    const pid = resolveActivePortfolioId(state);
    const dataMap = getPortfoliosDataMap(state);
    if (dataMap && dataMap[pid]) {
      return dataMap[pid];
    }
    return state?.widgets?.portfolio_vs_alternatives || {};
  }

  function getActivePortfolioStrategySource(state) {
    const pid = resolveActivePortfolioId(state);
    const activeData = getActivePortfolioData(state);
    const activeMeta =
      getTrackedPortfoliosList(state).find((p) => String(p.id) === pid) || {};
    return String(activeData?.strategy_source || activeMeta?.strategy_source || "").trim();
  }

  function resolveActiveDefensiveSweepTicker(stateOrProfile) {
    const prof =
      stateOrProfile && stateOrProfile.user_profile
        ? stateOrProfile.user_profile
        : stateOrProfile || {};
    return String(
      prof.defensive_sweep_ticker ||
        WC.defaults?.().default_defensive_sweep_ticker ||
        "BIL"
    )
      .trim()
      .toUpperCase();
  }

  function formatSignedPctInline(val, digits = 2) {
    const n = Number(val || 0);
    return `${n > 0 ? "+" : ""}${n.toFixed(digits)}%`;
  }

  function cagrTextClass(val) {
    if (val === null || val === undefined) return "";
    const n = Number(val);
    if (!Number.isFinite(n)) return "";
    return n > 0 ? "text-green" : n < 0 ? "text-red" : "";
  }

  function normalizeComparisonSeries(rawList, fromBacktestApi) {
    return (rawList || []).map((item) => {
      const dates = fromBacktestApi ? item.dates || [] : item.sampled_dates || [];
      const growth = fromBacktestApi
        ? item.growth_of_10000 || []
        : item.growth_of_10000 ||
          (item.equity_curve || []).map((v) => {
            const n = Number(v);
            return Number.isFinite(n) ? n * 100 : 0;
          });
      const drawdown = fromBacktestApi
        ? item.drawdown_pct || []
        : item.drawdown_curve || [];
      const exposure = fromBacktestApi
        ? item.exposure_pct || []
        : item.exposure_curve || [];
      const m = fromBacktestApi
        ? item.metrics || {}
        : {
            cagr: item.cagr,
            volatility_sigma: item.volatility_sigma,
            max_drawdown: item.max_drawdown,
            sharpe_ratio: item.sharpe_ratio,
            sortino_ratio: item.sortino_ratio,
            time_in_market: item.time_in_market,
          };
      return {
        name: String(item.name || ""),
        is_target: Boolean(item.is_target),
        trend_rule: String(item.trend_rule || "Buy & Hold"),
        window_start: item.window_start || (dates[0] || ""),
        window_end: item.window_end || (dates[dates.length - 1] || ""),
        window_note: item.window_note || "",
        is_truncated_window: Boolean(item.is_truncated_window),
        dates,
        growth,
        drawdown,
        exposure,
        metrics: {
          cagr: Number(m.cagr || 0),
          volatility_sigma: Number(m.volatility_sigma || 0),
          max_drawdown: Number(m.max_drawdown || 0),
          sharpe_ratio: Number(m.sharpe_ratio || 0),
          sortino_ratio: Number(m.sortino_ratio || 0),
          time_in_market: Number(m.time_in_market ?? 100),
        },
      };
    });
  }

  function getActiveSeriesAndBadge(state) {
    const activeData = getActivePortfolioData(state);
    const activeSweep = resolveActiveDefensiveSweepTicker(state);
    if (
      S.BACKTEST_WINDOW_DATA &&
      String(S.BACKTEST_WINDOW_DATA.portfolio_id || "") === resolveActivePortfolioId(state) &&
      String(S.BACKTEST_WINDOW_DATA.defensive_sweep_ticker || activeSweep)
        .trim()
        .toUpperCase() === activeSweep
    ) {
      const normalized = normalizeComparisonSeries(S.BACKTEST_WINDOW_DATA.series || [], true);
      const targetRow = normalized.find((s) => s.is_target) || normalized[0];
      const baseBadge = activeData.sample_basis_badge || {};
      const badge = {
        ...baseBadge,
        start_date: S.BACKTEST_WINDOW_DATA.start_date || baseBadge.start_date,
        end_date: S.BACKTEST_WINDOW_DATA.end_date || baseBadge.end_date,
        window_label:
          S.BACKTEST_WINDOW_DATA.start_date && S.BACKTEST_WINDOW_DATA.end_date
            ? `${S.BACKTEST_WINDOW_DATA.start_date} to ${S.BACKTEST_WINDOW_DATA.end_date}`
            : baseBadge.window_label,
        sample_years: S.BACKTEST_WINDOW_DATA.sample_years ?? baseBadge.sample_years,
        limiting_ticker: S.BACKTEST_WINDOW_DATA.limiting_ticker || baseBadge.limiting_ticker,
        historical_cagr_pct: targetRow
          ? targetRow.metrics.cagr
          : baseBadge.historical_cagr_pct,
        historical_volatility_sigma_pct: targetRow
          ? targetRow.metrics.volatility_sigma
          : baseBadge.historical_volatility_sigma_pct,
      };
      return { normalized, badge, fromBacktestApi: true };
    }
    return {
      normalized: normalizeComparisonSeries(activeData.portfolios || [], false),
      badge: activeData.sample_basis_badge || {},
      fromBacktestApi: false,
    };
  }

  function computeRangeWindowDates(rangeKey, endIsoRaw) {
    const endIso = String(endIsoRaw || WC.fmt.todayIsoLocal()).slice(0, 10);
    if (!rangeKey || rangeKey === "max") {
      return { start: null, end: null };
    }
    const parts = /^(\d{4})-(\d{2})-(\d{2})$/.exec(endIso);
    if (!parts) return { start: null, end: null };
    const yr = Number(parts[1]);
    const mo = Number(parts[2]);
    const dy = Number(parts[3]);
    const yrsBack =
      rangeKey === "1y"
        ? 1
        : rangeKey === "3y"
        ? 3
        : rangeKey === "5y"
        ? 5
        : rangeKey === "10y"
        ? 10
        : 0;
    if (!yrsBack) return { start: null, end: null };
    const targetYr = yr - yrsBack;
    const clampedDay =
      mo === 2 &&
      dy === 29 &&
      !(targetYr % 4 === 0 && (targetYr % 100 !== 0 || targetYr % 400 === 0))
        ? 28
        : dy;
    const startIso = `${String(targetYr).padStart(4, "0")}-${String(mo).padStart(2, "0")}-${String(
      clampedDay
    ).padStart(2, "0")}`;
    return { start: startIso, end: endIso };
  }

  function getActualReturnsScopeData(state, activeData) {
    const arRoot =
      activeData?.actual_returns ||
      state?.actual_returns ||
      state?.widgets?.portfolio_vs_alternatives?.actual_returns ||
      {};
    const pid = resolveActivePortfolioId(state);
    if (S.ACTUAL_RETURNS_SCOPE === "all") {
      return arRoot.all_accounts || arRoot.empty_scope || { has_history: false, windows: {} };
    }
    return (
      arRoot.portfolio ||
      (arRoot.by_portfolio && arRoot.by_portfolio[pid]) ||
      arRoot.empty_scope ||
      { has_history: false, windows: {} }
    );
  }

  function resolveActualReturnsWindow(scopeObj) {
    const wins = scopeObj?.windows || {};
    if (wins[S.ACTUAL_RETURNS_RANGE]) return wins[S.ACTUAL_RETURNS_RANGE];
    return wins.max || wins["1y"] || wins.ytd || Object.values(wins)[0] || null;
  }

  function invalidateTradeHistoryCache() {
    S.TRADE_HISTORY_DATA = null;
    S.TRADE_HISTORY_LOADING = false;
    S.TRADE_HISTORY_ERROR = "";
    S.TRADE_HISTORY_FETCH_SEQ += 1;
  }

  function computeProfileBacktestSig(profile) {
    const p = profile && typeof profile === "object" ? profile : {};
    return JSON.stringify([
      resolveActiveDefensiveSweepTicker(p),
      Number(p.slippage_rate_pct ?? 0.05),
      p.trend_strategy_overrides || {},
    ]);
  }

  function computePortfolioBacktestSig(state) {
    const p = state?.user_profile || {};
    const rev = state?.system_state?.state_revision ?? WC.state.revision ?? "";
    return JSON.stringify([
      resolveActiveDefensiveSweepTicker(p),
      Number(p.slippage_rate_pct ?? 0.05),
      p.trend_strategy_overrides || {},
      rev,
    ]);
  }

  function onProfileSynced(profile) {
    const prof = profile && typeof profile === "object" ? profile : WC.state.payload?.user_profile;
    if (!prof || typeof prof !== "object") return;
    const nextProfSig = computeProfileBacktestSig(prof);
    const nextSweep = resolveActiveDefensiveSweepTicker(prof);
    const sweepDiffers = Boolean(
      S.BACKTEST_WINDOW_DATA &&
        String(S.BACKTEST_WINDOW_DATA.defensive_sweep_ticker || "").trim().toUpperCase() !==
          nextSweep
    );
    const profDiffers =
      S.LAST_PROFILE_BACKTEST_SIG !== "" && nextProfSig !== S.LAST_PROFILE_BACKTEST_SIG;
    if (S.BACKTEST_WINDOW_DATA && (sweepDiffers || profDiffers)) {
      S.BACKTEST_WINDOW_DATA = null;
      S.BACKTEST_FETCH_SEQ += 1;
      S.ACTIVE_TIMEFRAME = "max";
      S.CUSTOM_ZOOM_WINDOW = null;
    }
    if (S.TRADE_HISTORY_DATA && (sweepDiffers || profDiffers)) {
      invalidateTradeHistoryCache();
      if (S.TRADE_HISTORY_ACCORDION_OPEN && WC.state.activeTab === "portfolios") {
        P.ensurePortfolioTradeHistoryLoaded?.(resolveActivePortfolioId(WC.state.payload));
      }
    }
    S.LAST_PROFILE_BACKTEST_SIG = nextProfSig;
  }

  function onStateUpdated(opts = {}) {
    const resetDirtyForms = Boolean(opts?.resetDirtyForms);
    const payload = opts?.payload || WC.state.payload;
    const nextSig = computePortfolioBacktestSig(payload);
    const nextProfSig = computeProfileBacktestSig(payload?.user_profile);
    const nextSweep = resolveActiveDefensiveSweepTicker(payload);
    const sweepChanged = Boolean(
      S.BACKTEST_WINDOW_DATA &&
        String(S.BACKTEST_WINDOW_DATA.defensive_sweep_ticker || "").trim().toUpperCase() !==
          nextSweep
    );
    const tradeSweepChanged = Boolean(
      S.TRADE_HISTORY_DATA &&
        String(S.TRADE_HISTORY_DATA.defensive_sweep_ticker || "").trim().toUpperCase() !==
          nextSweep
    );
    const sigChanged =
      S.LAST_BACKTEST_INVALIDATION_SIG !== "" && nextSig !== S.LAST_BACKTEST_INVALIDATION_SIG;

    if (resetDirtyForms) {
      S.IS_STRATEGY_DIRTY = false;
      S.BACKTEST_WINDOW_DATA = null;
      S.BACKTEST_FETCH_SEQ += 1;
      invalidateTradeHistoryCache();
      S.ACTIVE_TIMEFRAME = "max";
      S.CUSTOM_ZOOM_WINDOW = null;
      S.SELECTED_STRATEGY_OPTION = "";
    } else {
      if (S.BACKTEST_WINDOW_DATA && (sweepChanged || sigChanged)) {
        S.BACKTEST_WINDOW_DATA = null;
        S.BACKTEST_FETCH_SEQ += 1;
        S.ACTIVE_TIMEFRAME = "max";
        S.CUSTOM_ZOOM_WINDOW = null;
      }
      if (S.TRADE_HISTORY_DATA && (tradeSweepChanged || sigChanged)) {
        invalidateTradeHistoryCache();
      }
    }
    S.LAST_BACKTEST_INVALIDATION_SIG = nextSig;
    S.LAST_PROFILE_BACKTEST_SIG = nextProfSig;
    P.syncDraftSleevesFromState?.(resetDirtyForms);
    if (
      S.TRADE_HISTORY_ACCORDION_OPEN &&
      !S.TRADE_HISTORY_DATA &&
      !S.TRADE_HISTORY_LOADING &&
      WC.state.activeTab === "portfolios"
    ) {
      P.ensurePortfolioTradeHistoryLoaded?.(resolveActivePortfolioId(payload));
    }
  }

  function rerenderPortfoliosTab() {
    const grid = document.getElementById("dashboard-grid");
    const state = WC.state.payload;
    if (!grid || !state || WC.state.activeTab !== "portfolios") return;
    P.renderGrid?.(grid, state);
    initPopovers(grid);
    P.mountCharts?.(state);
  }

  function selectTrackedPortfolio(nextPid) {
    const cleanPid = String(nextPid || "").trim() || "primary";
    if (cleanPid === S.ACTIVE_PORTFOLIO_ID) return;
    S.ACTIVE_PORTFOLIO_ID = cleanPid;
    S.BACKTEST_WINDOW_DATA = null;
    invalidateTradeHistoryCache();
    S.TRADE_HISTORY_SLEEVE_FILTER = "all";
    S.PORTFOLIO_POSITIONS_ACCOUNT_FILTER = "all";
    S.IS_STRATEGY_DIRTY = false;
    P.syncDraftSleevesFromState?.(true);
    rerenderPortfoliosTab();
    if (S.TRADE_HISTORY_ACCORDION_OPEN) {
      P.ensurePortfolioTradeHistoryLoaded?.(cleanPid);
    }
    if (S.CUSTOM_ZOOM_WINDOW) {
      P.fetchBacktestWindow?.(
        cleanPid,
        S.CUSTOM_ZOOM_WINDOW.start,
        S.CUSTOM_ZOOM_WINDOW.end
      );
    } else if (S.ACTIVE_TIMEFRAME !== "max") {
      const activeData = getActivePortfolioData(WC.state.payload);
      const endIso = activeData?.sample_basis_badge?.end_date || WC.fmt.todayIsoLocal();
      const win = computeRangeWindowDates(S.ACTIVE_TIMEFRAME, endIso);
      P.fetchBacktestWindow?.(cleanPid, win.start, win.end);
    }
  }

  function formatAssetClassLabel(clsRaw) {
    const k = String(clsRaw || "stock").trim().toLowerCase();
    if (k === "bond") return "Bond";
    if (k === "cash") return "Cash";
    if (k === "other") return "Other";
    return "Stock";
  }

  function ownerLabelFor(ownerRaw) {
    const owners = WC.domain.getOwnerLabels();
    const key = String(ownerRaw || "person_1").trim().toLowerCase();
    if (key === "person_2") return owners.p2;
    if (key === "joint") return "Joint";
    return owners.p1;
  }

  Object.assign(P, {
    formatAssetClassLabel,
    ownerLabelFor,
    getTrackedPortfoliosList,
    getPortfoliosDataMap,
    resolveActivePortfolioId,
    getActivePortfolioData,
    getActivePortfolioStrategySource,
    resolveActiveDefensiveSweepTicker,
    formatSignedPctInline,
    cagrTextClass,
    normalizeComparisonSeries,
    getActiveSeriesAndBadge,
    computeRangeWindowDates,
    getActualReturnsScopeData,
    resolveActualReturnsWindow,
    invalidateTradeHistoryCache,
    computeProfileBacktestSig,
    computePortfolioBacktestSig,
    onProfileSynced,
    onStateUpdated,
    rerenderPortfoliosTab,
    selectTrackedPortfolio,
  });
})();
