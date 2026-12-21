/**
 * Ebenezer Money Financial Guides, Legal Pages & Datafile Switcher (`eb_guides_legal.js`)
 *
 * Implements the safe GFM Markdown + Plotly guide reader (`#guides-panel`), `#legal-panel`,
 * `#sample-picker-dialog`, and datafile switching.
 *
 * Zero financial math runs in JavaScript; zero raw hex or hardcoded rgba literals.
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before eb_guides_legal.js");
  }

  const { escapeHtml } = WC.fmt;
  const {
    showNotice,
    withGlobalBusy,
    runUiAsync,
    closeOpenPopovers,
    renderHeader: renderHeaderAndTabs,
    flushPendingTabsSaveOnly,
    getActiveTabExitFlushFn,
  } = WC.ui;
  const {
    fetchJson: serverFetchJson,
    request: apiRequest,
    refreshDashboard: refreshDashboardPayload,
  } = WC.api;

  const LEGAL_SLUGS = WC.legal?.slugs || ["about", "privacy", "terms", "disclaimer"];

  const GUIDE_RELATED_TAB_LABELS = {
    overview: "Overview",
    accounts: "Accounts",
    portfolio: "Portfolios",
    portfolios: "Portfolios",
    reports: "Reports",
    guides: "Guides",
    projections: "Projections",
    settings: "Settings",
  };

  const LEGAL_PAGE_META = {
    about: { nav_label: "About", title: "About Ebenezer Money" },
    privacy: { nav_label: "Privacy Policy", title: "Privacy Policy" },
    terms: { nav_label: "Terms & License", title: "Terms of Service & License" },
    disclaimer: { nav_label: "Disclaimer", title: "Disclaimer" },
  };

  function detectCoarseOsFamily(rawPlatform, rawUserAgent) {
    let combined = "";
    if (rawPlatform !== undefined || rawUserAgent !== undefined) {
      combined = `${String(rawPlatform || "")} ${String(rawUserAgent || "")}`;
    } else if (typeof navigator !== "undefined" && navigator) {
      combined = `${String(navigator.userAgentData?.platform || "")} ${String(
        navigator.platform || ""
      )} ${String(navigator.userAgent || "")}`;
    }
    if (/\bwin(?:dows|32|64|nt|ce)\b/i.test(combined)) {
      return "Windows";
    }
    if (/mac|darwin|iphone|ipad|ipod/i.test(combined)) {
      return "macOS";
    }
    if (/linux|x11|ubuntu|debian|fedora|cros|android/i.test(combined)) {
      return "Linux";
    }
    if (typeof process !== "undefined" && process && typeof process.platform === "string") {
      if (process.platform === "darwin") return "macOS";
      if (process.platform === "win32") return "Windows";
    }
    return "Linux";
  }

  function buildZeroPiiFeedbackMailtoUrl({ runtimeConfig, platform, userAgent } = {}) {
    const rt = runtimeConfig || WC.state.runtimeConfig || {};
    const supportEmail =
      String(rt.support_email || "support@ebenezermoney.com").trim() || "support@ebenezermoney.com";
    const appVer = String(
      rt.app_version || WC.state.payload?.system_state?.app_version || ""
    )
      .trim()
      .replace(/[^0-9A-Za-z._+-]/g, "");
    const rawTaxYr = Number(
      rt.statutory_tax_model_year || WC.state.payload?.tax_assumptions?.tax_year
    );
    const taxYrStr = Number.isInteger(rawTaxYr) && rawTaxYr > 0 ? String(rawTaxYr) : "";
    const hasExplicitOs = platform !== undefined || userAgent !== undefined;
    const osFamily = hasExplicitOs
      ? detectCoarseOsFamily(platform, userAgent)
      : detectCoarseOsFamily();
    const verToken = appVer ? ` v${appVer}` : "";
    const subject = `Ebenezer Money${verToken} Feedback (${osFamily})`;
    const bodyLines = [
      ...(appVer ? [`App Version: ${appVer}`] : []),
      ...(taxYrStr ? [`Tax Rules Year: ${taxYrStr}`] : []),
      `OS Family: ${osFamily}`,
      "",
      "Feedback or issue summary:",
      "",
    ];
    return `mailto:${supportEmail}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(
      bodyLines.join("\n")
    )}`;
  }

  function syncFeedbackMailtoLinks(root = document) {
    if (!root || typeof root.querySelectorAll !== "function") return;
    const href = buildZeroPiiFeedbackMailtoUrl();
    root.querySelectorAll("[data-feedback-mailto]").forEach((el) => {
      el.setAttribute("href", href);
    });
  }

  let GUIDES_TRACKS = [];
  let GUIDES_CATALOG = null;
  let GUIDES_CATALOG_INFLIGHT = null;
  let SELECTED_GUIDE_TRACK = "all";
  let GUIDES_SEARCH_QUERY = "";
  let ACTIVE_GUIDE_SLUG = null;
  let ACTIVE_GUIDE_DETAIL = null;
  let SAVED_CATALOG_SCROLL_Y = 0;
  let GUIDE_LOAD_SEQ = 0;
  let PENDING_GUIDE_SLUG = null;
  const GUIDE_DETAILS_CACHE = new Map();
  const GUIDE_INFLIGHT_FETCHES = new Map();
  const INVALID_GUIDE_SLUG = Symbol("invalid_guide_slug");
  let LEGAL_LOAD_ERROR = "";
  const LEGAL_PAGES_CACHE = Object.create(null);

  function guideSlugFromHash(rawHash) {
    const clean = String(rawHash || "")
      .replace(/^#\/?/, "")
      .split("?")[0]
      .trim()
      .replace(/\/+$/, "");
    if (!/^guides\/.+/i.test(clean)) return null;
    const rawSlug = clean.slice(7).trim();
    if (!rawSlug || rawSlug.includes("/")) return INVALID_GUIDE_SLUG;
    try {
      const decoded = decodeURIComponent(rawSlug).trim().toLowerCase();
      return decoded && !decoded.includes("/") ? decoded : INVALID_GUIDE_SLUG;
    } catch (_) {
      return INVALID_GUIDE_SLUG;
    }
  }

  function restoreCatalogScrollPosition() {
    const targetY = SAVED_CATALOG_SCROLL_Y;
    if (targetY <= 0 || typeof window === "undefined" || typeof window.scrollTo !== "function") return;
    const doScroll = () => window.scrollTo(0, targetY);
    if (typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(doScroll);
    } else {
      doScroll();
    }
  }

  function scrollGuideReaderToTop() {
    if (typeof window !== "undefined" && typeof window.scrollTo === "function") {
      window.scrollTo({ top: 0, behavior: "auto" });
      return;
    }
    const panel = document.getElementById("guides-panel");
    if (panel && typeof panel.scrollIntoView === "function") {
      panel.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  let GUIDE_ANCHOR_HIGHLIGHT_TIMER = null;

  function applyGuideAnchorHighlight(targetEl) {
    if (!targetEl || !targetEl.classList) return;
    const panel = document.getElementById("guides-panel");
    if (panel && typeof panel.querySelectorAll === "function") {
      panel.querySelectorAll(".guide-anchor-highlight").forEach((el) => {
        el.classList.remove("guide-anchor-highlight");
      });
    }
    if (GUIDE_ANCHOR_HIGHLIGHT_TIMER) {
      clearTimeout(GUIDE_ANCHOR_HIGHLIGHT_TIMER);
      GUIDE_ANCHOR_HIGHLIGHT_TIMER = null;
    }
    targetEl.classList.add("guide-anchor-highlight");
    GUIDE_ANCHOR_HIGHLIGHT_TIMER = setTimeout(() => {
      targetEl.classList.remove("guide-anchor-highlight");
      GUIDE_ANCHOR_HIGHLIGHT_TIMER = null;
    }, 3400);
  }

  function scrollGuideReaderToAnchor(anchorId) {
    const cleanAnchor = String(anchorId || "").trim().toLowerCase();
    if (!cleanAnchor) {
      scrollGuideReaderToTop();
      return;
    }
    const doScroll = () => {
      const panel = document.getElementById("guides-panel");
      const targetEl =
        (panel && typeof panel.querySelector === "function"
          ? panel.querySelector(`[id="${cleanAnchor}"]`)
          : null) || (typeof document !== "undefined" ? document.getElementById(cleanAnchor) : null);
      if (targetEl) {
        if (typeof targetEl.scrollIntoView === "function") {
          targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
        }
        applyGuideAnchorHighlight(targetEl);
      } else {
        scrollGuideReaderToTop();
      }
    };
    if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(doScroll);
    } else {
      doScroll();
    }
  }

  function bindAppBarHeightObserver() {
    const appBar = document.querySelector(".app-bar");
    const rootStyle = typeof document !== "undefined" ? document.documentElement?.style : null;
    if (!appBar || !rootStyle || typeof rootStyle.setProperty !== "function") return;
    const syncHeight = () => {
      const rect = typeof appBar.getBoundingClientRect === "function" ? appBar.getBoundingClientRect() : null;
      const h = Math.ceil(Number(rect?.height || appBar.offsetHeight || 56));
      if (h > 0) {
        rootStyle.setProperty("--eb-app-bar-height", `${h}px`);
      }
    };
    syncHeight();
    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(syncHeight);
      ro.observe(appBar);
    } else if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("resize", syncHeight);
    }
  }

  function bindMobileNavDrawer() {
    const drawer = document.getElementById("app-mobile-nav-panel");
    const toggleBtn = document.getElementById("btn-mobile-menu");
    if (!drawer) return;
    const hideDrawer = () => {
      if (typeof drawer.matches === "function" && drawer.matches(":popover-open") && typeof drawer.hidePopover === "function") {
        drawer.hidePopover();
      }
    };
    drawer.addEventListener("toggle", (e) => {
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-expanded", e?.newState === "open" ? "true" : "false");
      }
    });
    drawer.addEventListener("click", (e) => {
      if (e.target.closest("[data-app-tab], #btn-refresh-now")) {
        hideDrawer();
      }
    });
    document.getElementById("app-bar-datafile-select")?.addEventListener("change", hideDrawer);
    if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
      const desktopMq = window.matchMedia("(min-width: 721px)");
      const onMediaChange = (evt) => {
        if (evt.matches) hideDrawer();
      };
      if (typeof desktopMq.addEventListener === "function") {
        desktopMq.addEventListener("change", onMediaChange);
      }
    }
  }

  function resolveEmbeddedLegalPage(slug) {
    if (LEGAL_PAGES_CACHE[slug]) return LEGAL_PAGES_CACHE[slug];
    const rtPages = WC.state.runtimeConfig?.legal_pages;
    if (rtPages && typeof rtPages === "object") {
      if (Array.isArray(rtPages)) {
        const found = rtPages.find((p) => p && String(p.slug || "").toLowerCase() === slug);
        if (found) {
          LEGAL_PAGES_CACHE[slug] = found;
          return found;
        }
      } else if (rtPages[slug] && typeof rtPages[slug] === "object") {
        LEGAL_PAGES_CACHE[slug] = rtPages[slug];
        return rtPages[slug];
      }
    }
    return null;
  }

  function renderLegalPanel(pageDetail) {
    const panel = document.getElementById("legal-panel");
    if (!panel) return;
    const slug = WC.state.activeLegalSlug || String(pageDetail?.slug || "about");
    const backTab = WC.domain.TAB_IDS.includes(WC.state.lastAppTab) ? WC.state.lastAppTab : "overview";
    const backLabel = GUIDE_RELATED_TAB_LABELS[backTab] || "Overview";
    const pillLinksHtml = LEGAL_SLUGS.map((s) => {
      const meta = LEGAL_PAGE_META[s] || { nav_label: s };
      const isActive = s === slug;
      return `<a href="#${escapeHtml(s)}" class="pill-btn ${
        isActive ? "is-active" : ""
      }" data-legal-link="${escapeHtml(s)}" ${
        isActive ? 'aria-current="page"' : ""
      }>${escapeHtml(meta.nav_label)}</a>`;
    }).join("");
    const pageTitle = (LEGAL_PAGE_META[slug] && LEGAL_PAGE_META[slug].title) || slug;
    const bodyHtml =
      pageDetail && pageDetail.body_html
        ? String(pageDetail.body_html)
        : pageDetail && pageDetail.body_markdown
        ? renderMarkdownHtml(pageDetail.body_markdown, {
            chartsMap: null,
            demoteHeadings: true,
            tableRegionLabel: "Legal reference table",
          })
        : LEGAL_LOAD_ERROR
        ? `<div class="legal-error-state" id="legal-panel-error" role="alert">
            <p style="margin:0 0 0.5rem;">Could not load ${escapeHtml(pageTitle)}: ${escapeHtml(
            LEGAL_LOAD_ERROR
          )}</p>
            <button type="button" class="btn btn-primary btn-sm" id="btn-retry-legal-page" data-retry-legal-slug="${escapeHtml(
              slug
            )}">Retry</button>
          </div>`
        : `<p class="field-hint">Loading ${escapeHtml(pageTitle)}…</p>`;
    const feedbackCtaHtml =
      slug === "about" && !(typeof WC.isStaticDemo === "function" && WC.isStaticDemo())
        ? `<div class="legal-feedback-cta">
            <a href="${escapeHtml(
              buildZeroPiiFeedbackMailtoUrl()
            )}" class="btn btn-sm" id="about-feedback-link" data-feedback-mailto="true">Send feedback</a>
            <span class="field-hint">Pre-fills only app version, tax rules year, and OS family — zero personal or account data.</span>
          </div>`
        : "";
    panel.innerHTML = `
      <div class="legal-toolbar">
        <button type="button" class="btn btn-sm" id="btn-close-legal-page" data-close-legal-page="true">← Back to ${escapeHtml(
          backLabel
        )}</button>
        <nav class="legal-pill-links" aria-label="Information and legal pages">${pillLinksHtml}</nav>
      </div>
      <article class="widget-card is-wide legal-page-card" data-legal-slug="${escapeHtml(slug)}">
        <div class="guide-markdown-body legal-markdown-body">${bodyHtml}</div>
        ${feedbackCtaHtml}
      </article>
    `;
  }

  async function ensureLegalPageLoadedAndRender(slug) {
    const clean = WC.legal.slugFromHash(slug);
    if (!clean) return;
    LEGAL_LOAD_ERROR = "";
    let detail = resolveEmbeddedLegalPage(clean);
    if (!detail) {
      renderLegalPanel(null);
      try {
        detail = await serverFetchJson(`/api/legal/${encodeURIComponent(clean)}`);
        if (detail && typeof detail === "object") {
          LEGAL_PAGES_CACHE[clean] = detail;
        }
      } catch (err) {
        const msg = (err && (err.userMessage || err.message)) || String(err);
        LEGAL_LOAD_ERROR = msg;
        showNotice(`Could not load page: ${msg}`, true);
      }
    }
    if (WC.state.activeLegalSlug === clean) {
      renderLegalPanel(detail);
    }
  }

  function openLegalPage(slug, { updateHash = true } = {}) {
    const clean = WC.legal.slugFromHash(slug);
    if (!clean) return undefined;
    const navSeq = typeof WC.nav?.nextSeq === "function" ? WC.nav.nextSeq() : 0;
    const enteringFromTab = !WC.state.activeLegalSlug;
    if (enteringFromTab && WC.domain.TAB_IDS.includes(WC.state.activeTab)) {
      WC.state.lastAppTab = WC.state.activeTab;
    }
    const exitFlushFn = enteringFromTab ? getActiveTabExitFlushFn("") : null;
    const finishOpen = () => {
      WC.state.activeLegalSlug = clean;
      if (updateHash && typeof window !== "undefined" && window.location.hash !== `#${clean}`) {
        window.location.hash = clean;
      }
      showNotice("");
      renderHeaderAndTabs();
      const res = WC.renderDashboardGrid();
      const panel = document.getElementById("legal-panel");
      if (panel && typeof panel.scrollIntoView === "function") {
        panel.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      return res;
    };
    if (exitFlushFn) {
      return (async () => {
        const flushOk = await exitFlushFn();
        if (flushOk === false) {
          renderHeaderAndTabs();
          return false;
        }
        if (typeof WC.nav?.isSeqCurrent === "function" && !WC.nav.isSeqCurrent(navSeq)) {
          return undefined;
        }
        return finishOpen();
      })();
    }
    return finishOpen();
  }

  function closeLegalPage() {
    const targetTab = WC.domain.TAB_IDS.includes(WC.state.lastAppTab) ? WC.state.lastAppTab : "overview";
    return WC.selectAppTab(targetTab);
  }

  // -------------------------------------------------------------------------
  // Shared Safe Markdown-to-HTML Renderer (`DRY-29`, `MF-13`) & Guides Library
  // -------------------------------------------------------------------------
  const INTERNAL_GUIDE_HREF_RE =
    /^\/guides\/([a-z0-9]+(?:-[a-z0-9]+)*)\/(?:#([a-z0-9]+(?:-[a-z0-9]+)*))?$/;
  const ALLOWED_SAFE_HREF_RE =
    /^(?:https:\/\/[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+|mailto:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\/guides\/[a-z0-9]+(?:-[a-z0-9]+)*\/(?:#[a-z0-9]+(?:-[a-z0-9]+)*)?)$/;

  function slugifyHeading(headingText) {
    const plain = String(headingText || "")
      .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, "$1")
      .replace(/[`*_~]+/g, "")
      .replace(/['\u2019]/g, "");
    return plain
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "");
  }

  function sanitizeSafeHref(rawHref) {
    if (typeof rawHref !== "string") return null;
    const clean = rawHref.trim();
    if (!clean || !ALLOWED_SAFE_HREF_RE.test(clean)) return null;
    return clean;
  }

  function formatInlineMarkdown(rawText) {
    const tokens = [];
    const stash = (frag) => {
      const idx = tokens.length;
      tokens.push(frag);
      return `\u0000TOK_${idx}\u0000`;
    };
    let text = String(rawText ?? "").replace(/`([^`]+)`/g, (_m, inner) =>
      stash(`<code>${escapeHtml(inner)}</code>`)
    );
    text = text.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (full, labelRaw, hrefRaw) => {
      const cleanHref = sanitizeSafeHref(hrefRaw);
      if (!cleanHref) return escapeHtml(full);
      const safeLabel = escapeHtml(labelRaw).replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      const guideMatch = INTERNAL_GUIDE_HREF_RE.exec(cleanHref);
      if (guideMatch) {
        const targetSlug = escapeHtml(guideMatch[1]);
        const targetAnchor = guideMatch[2] ? escapeHtml(guideMatch[2]) : "";
        const anchorAttr = targetAnchor ? ` data-open-guide-anchor="${targetAnchor}"` : "";
        return stash(
          `<a href="#guides/${targetSlug}" data-open-guide="${targetSlug}"${anchorAttr}>${safeLabel}</a>`
        );
      }
      const safeHref = escapeHtml(cleanHref);
      if (cleanHref.startsWith("https://")) {
        return stash(
          `<a href="${safeHref}" target="_blank" rel="noopener noreferrer">${safeLabel}</a>`
        );
      }
      return stash(`<a href="${safeHref}">${safeLabel}</a>`);
    });
    let safe = escapeHtml(text);
    safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
    safe = safe.replace(/\u0000TOK_(\d+)\u0000/g, (_m, idxStr) => tokens[Number(idxStr)] || "");
    return safe;
  }

  function renderMarkdownHtml(
    bodyMarkdown,
    { chartsMap = null, demoteHeadings = false, tableRegionLabel = "Guide comparison table" } = {}
  ) {
    const lines = String(bodyMarkdown || "").split(/\r?\n/);
    const out = [];
    const seenHeadingIds = new Map();
    let i = 0;
    const charts = chartsMap || {};

    const renderChartFigure = (chartId) => {
      const spec = charts[chartId] || {};
      const title = String(spec.title || "").trim();
      const subtitle = String(spec.subtitle || "").trim();
      const captionHtml = title
        ? `<figcaption class="guide-chart-caption"><strong>${escapeHtml(title)}</strong>${
            subtitle ? ` — <span>${escapeHtml(subtitle)}</span>` : ""
          }</figcaption>`
        : "";
      return `
        <figure class="guide-chart-figure" data-guide-chart-figure="${escapeHtml(chartId)}">
          ${captionHtml}
          <div id="guide-chart-host-${escapeHtml(chartId)}" class="plotly-chart-host guide-plotly-host" data-guide-chart-id="${escapeHtml(
        chartId
      )}" role="img" aria-label="${escapeHtml(title || chartId)}"></div>
        </figure>`;
    };

    while (i < lines.length) {
      const trimmed = lines[i].trim();
      if (!trimmed) {
        i += 1;
        continue;
      }

      if (trimmed.startsWith("```")) {
        i += 1;
        const codeLines = [];
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        out.push(`<pre class="guide-code-block"><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
        continue;
      }

      const chartMatch = chartsMap ? /^\{\{chart:([A-Za-z0-9_-]+)\}\}$/.exec(trimmed) : null;
      if (chartMatch) {
        out.push(renderChartFigure(chartMatch[1]));
        i += 1;
        continue;
      }

      if (/^(?:---|\*\*\*|___)\s*$/.test(trimmed)) {
        out.push(demoteHeadings ? "<hr>" : '<hr class="dialog-divider">');
        i += 1;
        continue;
      }

      if (trimmed.startsWith("#")) {
        const hashMatch = /^(#+)(.*)$/.exec(trimmed);
        const hashes = hashMatch ? hashMatch[1].length : 1;
        const headingText = hashMatch ? hashMatch[2].trim() : "";
        if (!headingText) {
          i += 1;
          continue;
        }
        const clampedHashes = Math.min(6, Math.max(1, hashes));
        const tag = demoteHeadings
          ? `h${Math.min(6, clampedHashes + 1)}`
          : clampedHashes <= 2
          ? "h3"
          : clampedHashes === 3
          ? "h4"
          : clampedHashes === 4
          ? "h5"
          : "h6";
        const baseId = slugifyHeading(headingText);
        let idAttr = "";
        if (baseId) {
          const count = (seenHeadingIds.get(baseId) || 0) + 1;
          seenHeadingIds.set(baseId, count);
          const finalId = count === 1 ? baseId : `${baseId}-${count}`;
          idAttr = ` id="${escapeHtml(finalId)}"`;
        }
        out.push(`<${tag}${idAttr}>${formatInlineMarkdown(headingText)}</${tag}>`);
        i += 1;
        continue;
      }

      if (trimmed.startsWith(">")) {
        const quoteParts = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          const qLine = lines[i].trim().replace(/^>\s?/, "");
          if (qLine) quoteParts.push(qLine);
          i += 1;
        }
        if (quoteParts.length > 0) {
          out.push(
            `<blockquote class="guide-blockquote">${formatInlineMarkdown(
              quoteParts.join(" ")
            )}</blockquote>`
          );
        }
        continue;
      }

      if (
        trimmed.includes("|") &&
        i + 1 < lines.length &&
        /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
      ) {
        const splitCells = (rowStr) =>
          rowStr
            .trim()
            .replace(/^\|/, "")
            .replace(/\|$/, "")
            .split("|")
            .map((c) => c.trim());
        const headers = splitCells(lines[i]);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
          bodyRows.push(splitCells(lines[i]));
          i += 1;
        }
        const isNumericCell = (raw) => {
          const plain = String(raw || "")
            .replace(/[*`_~]/g, "")
            .trim();
          if (!plain || plain === "—" || plain === "-" || plain === "N/A") return true;
          if (!/\d/.test(plain)) return false;
          // Reject multi-word prose sentences; accept concise numeric values, ranges, ratios & units
          const words = plain.split(/\s+/).filter(Boolean);
          if (words.length > 3) return false;
          return /^[<>~≈+\-−$€£¥(]*\d[\d,.\s/%×x+\-−–$kKmMbByYrRsS()]*$/.test(plain);
        };
        const colIsNumeric = headers.map((_h, cIdx) => {
          if (cIdx === 0 || bodyRows.length === 0) return false;
          const nonEmpty = bodyRows
            .map((r) => (r[cIdx] == null ? "" : String(r[cIdx]).trim()))
            .filter(Boolean);
          if (nonEmpty.length === 0) return false;
          const numCount = nonEmpty.filter(isNumericCell).length;
          return numCount / nonEmpty.length >= 0.7;
        });
        const theadHtml = headers
          .map((h, cIdx) => {
            const cls = colIsNumeric[cIdx] ? ' class="num-col"' : "";
            return `<th scope="col"${cls}>${formatInlineMarkdown(h)}</th>`;
          })
          .join("");
        const tbodyHtml = bodyRows
          .map(
            (r) =>
              `<tr>${r
                .map((cell, cIdx) => {
                  if (cIdx === 0) {
                    return `<th scope="row">${formatInlineMarkdown(cell)}</th>`;
                  }
                  const cls = colIsNumeric[cIdx] ? ' class="num-col"' : "";
                  return `<td${cls}>${formatInlineMarkdown(cell)}</td>`;
                })
                .join("")}</tr>`
          )
          .join("");
        out.push(
          `<div tabindex="0" role="region" aria-label="${escapeHtml(
            tableRegionLabel
          )}" class="table-wrapper guide-table-wrapper"><table class="data-table guide-data-table"><thead><tr>${theadHtml}</tr></thead><tbody>${tbodyHtml}</tbody></table></div>`
        );
        continue;
      }

      if (/^[-*]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          items.push(lines[i].trim().replace(/^[-*]\s+/, ""));
          i += 1;
        }
        out.push(
          `<ul>${items.map((it) => `<li>${formatInlineMarkdown(it)}</li>`).join("")}</ul>`
        );
        continue;
      }

      if (/^\d+\.\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
          i += 1;
        }
        out.push(
          `<ol>${items.map((it) => `<li>${formatInlineMarkdown(it)}</li>`).join("")}</ol>`
        );
        continue;
      }

      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !/^(?:---|\*\*\*|___)\s*$/.test(lines[i].trim()) &&
        !lines[i].trim().startsWith("#") &&
        !lines[i].trim().startsWith("```") &&
        !lines[i].trim().startsWith(">") &&
        !/^[-*]\s+/.test(lines[i].trim()) &&
        !/^\d+\.\s+/.test(lines[i].trim()) &&
        !(chartsMap && /^\{\{chart:[A-Za-z0-9_-]+\}\}$/.test(lines[i].trim())) &&
        !(
          lines[i].trim().includes("|") &&
          i + 1 < lines.length &&
          /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
        )
      ) {
        paraLines.push(lines[i].trim());
        i += 1;
      }
      const paraJoined = paraLines.join(" ");
      if (paraJoined) {
        let formattedPara = formatInlineMarkdown(paraJoined);
        if (chartsMap) {
          formattedPara = formattedPara.replace(
            /\{\{chart:([A-Za-z0-9_-]+)\}\}/g,
            (_m, cid) => `</p>${renderChartFigure(cid)}<p>`
          );
        }
        out.push(`<p>${formattedPara}</p>`.replace(/<p>\s*<\/p>/g, ""));
      } else {
        i += 1;
      }
    }
    return out.join("\n");
  }

  function renderGuideMarkdownHtml(bodyMarkdown, chartsMap) {
    return renderMarkdownHtml(bodyMarkdown, { chartsMap: chartsMap || {}, demoteHeadings: false });
  }

  function mountGuidePlotlyCharts(chartsMap) {
    const panel = document.getElementById("guides-panel");
    if (!panel || !window.Plotly || typeof window.Plotly.react !== "function") return;
    const cfg = WC.viz();
    const coneCfg = cfg.wealth_cone || {};
    const chartCfg = cfg.charts || {};
    const compactBreakpoint = Number(chartCfg.compact_breakpoint_px || 520);
    const compactLegendSize = Number(chartCfg.legend_font_size_compact || 9.5);
    const charts = chartsMap || (ACTIVE_GUIDE_DETAIL && ACTIVE_GUIDE_DETAIL.charts) || {};
    panel.querySelectorAll("[data-guide-chart-id]").forEach((hostEl) => {
      const cid = hostEl.getAttribute("data-guide-chart-id");
      const spec = cid ? charts[cid] : null;
      if (!spec || !Array.isArray(spec.data)) return;

      const traces = JSON.parse(JSON.stringify(spec.data));
      const baseLayout = JSON.parse(JSON.stringify(spec.layout || {}));
      const isCompact = (hostEl.clientWidth || window.innerWidth || 800) < compactBreakpoint;
      delete baseLayout.width;
      if (spec.title) {
        delete baseLayout.title;
      }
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
      window.Plotly.react(hostEl, traces, WC.charts.withBrandStamp(layout), {
        responsive: true,
        displayModeBar: false,
      });
    });
  }

  const GUIDE_TRACK_DESCRIPTIONS = {
    saving_and_compounding:
      "Savings rates, compounding math, Target FI milestones, and building momentum through bull and bear markets.",
    safe_withdrawals_and_guardrails:
      "Safe withdrawal rates, sequence-of-returns stress checks, defensive cash reserves, and flexible spending rules.",
    taxes_roth_and_healthcare:
      "Multi-year Roth conversions, capital gains stacking, pre-Medicare ACA credits, IRMAA tiers, and required RMDs.",
    diversification_bonds_and_trend_rules:
      "Multi-asset diversification, bond and TIPS behavior, Single/Multi-Moving Average trend rules, and rebalancing.",
  };

  function renderGuidesPanel() {
    const panel = document.getElementById("guides-panel");
    if (!panel) return;

    const tracks = GUIDES_TRACKS || [];
    const catalog = GUIDES_CATALOG || [];
    const trackTitleById = new Map(
      tracks.map((t) => [String(t.track_id || t.id || ""), String(t.track_title || t.title || "")])
    );
    const trackOrderById = new Map(
      tracks.map((t, idx) => [
        String(t.track_id || t.id || ""),
        Number(t.track_order || idx + 1),
      ])
    );
    const guidesByTrack = new Map();
    catalog.forEach((g) => {
      const tid = String(g.track_id || "");
      if (!guidesByTrack.has(tid)) guidesByTrack.set(tid, []);
      guidesByTrack.get(tid).push(g);
    });

    if (ACTIVE_GUIDE_DETAIL && ACTIVE_GUIDE_SLUG) {
      const d = ACTIVE_GUIDE_DETAIL;
      const dTrackId = String(d.track_id || "");
      const trackLbl =
        String(d.track_title || "").trim() ||
        trackTitleById.get(dTrackId) ||
        "Guide";
      const siblings = guidesByTrack.get(dTrackId) || [];
      const sibIdx = siblings.findIndex((s) => String(s.slug) === String(d.slug));
      const partText =
        sibIdx >= 0 && siblings.length > 0 ? `Part ${sibIdx + 1} of ${siblings.length}` : "";
      const curCatIdx = catalog.findIndex((s) => String(s.slug) === String(d.slug));
      const prevGuide = curCatIdx > 0 ? catalog[curCatIdx - 1] : null;
      const nextGuide =
        curCatIdx >= 0 && curCatIdx < catalog.length - 1 ? catalog[curCatIdx + 1] : null;
      const readerNavHtml =
        prevGuide || nextGuide
          ? `<nav class="guide-reader-nav" aria-label="Guide sequence navigation">
              <div>${
                prevGuide
                  ? `<button type="button" class="btn btn-sm" data-open-guide="${escapeHtml(
                      prevGuide.slug
                    )}">← Previous: ${escapeHtml(prevGuide.title)}</button>`
                  : ""
              }</div>
              <div>${
                nextGuide
                  ? `<button type="button" class="btn btn-primary btn-sm" data-open-guide="${escapeHtml(
                      nextGuide.slug
                    )}">Next: ${escapeHtml(nextGuide.title)} →</button>`
                  : ""
              }</div>
            </nav>`
          : "";
      panel.innerHTML = `
        <article class="widget-card is-wide guide-reader-card" data-guide-reader="${escapeHtml(d.slug)}">
          <div class="guide-reader-toolbar" role="region" aria-label="Guide navigation">
            <button type="button" class="btn btn-sm guide-reader-back-btn" id="btn-back-to-guides">← All guides</button>
            <div class="guide-reader-bar-context">
              ${partText ? `<span class="guide-part-badge">${escapeHtml(partText)}</span>` : ""}
              <span class="guide-reader-bar-title">${escapeHtml(d.title)}</span>
            </div>
            <div class="guide-reader-bar-actions">
              ${
                prevGuide
                  ? `<button type="button" class="btn btn-sm guide-reader-step-btn" data-open-guide="${escapeHtml(
                      prevGuide.slug
                    )}" aria-label="Previous guide: ${escapeHtml(prevGuide.title)}">← Prev</button>`
                  : ""
              }
              ${
                nextGuide
                  ? `<button type="button" class="btn btn-sm guide-reader-step-btn" data-open-guide="${escapeHtml(
                      nextGuide.slug
                    )}" aria-label="Next guide: ${escapeHtml(nextGuide.title)}">Next →</button>`
                  : ""
              }
            </div>
          </div>
          <header class="guide-reader-header">
            <div class="guide-reader-meta">
              ${partText ? `<span class="guide-part-badge">${escapeHtml(partText)}</span>` : ""}
              <span class="freshness-badge">${escapeHtml(trackLbl)}</span>
              <span class="field-hint">${Number(d.reading_minutes || 5)} min read</span>
            </div>
            <h2>${escapeHtml(d.title)}</h2>
            <p class="guide-reader-lead">${escapeHtml(d.summary)}</p>
          </header>
          <div class="guide-markdown-body">
            ${renderGuideMarkdownHtml(d.body_markdown, d.charts || {})}
          </div>
          ${readerNavHtml}
        </article>`;
      mountGuidePlotlyCharts(d.charts || {});
      return;
    }

    const GUIDE_STOPWORDS = new Set([
      "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
      "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
      "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "might",
      "my", "no", "not", "of", "on", "or", "should", "so", "than", "that", "the",
      "their", "them", "then", "there", "these", "they", "this", "those", "to",
      "up", "versus", "vs", "was", "were", "what", "when", "where", "which",
      "while", "who", "why", "will", "with", "would", "you", "your",
    ]);

    function tokenizeGuideSearchQuery(rawQuery) {
      const normalized = String(rawQuery || "")
        .toLowerCase()
        .replace(/(\d),(?=\d)/g, "$1")
        .replace(/(\d+)\(([a-z])\)/g, "$1$2")
        .replace(/[^\w%/&-]+/g, " ")
        .trim();
      if (!normalized) return [];
      const rawTokens = [];
      const seen = new Set();
      for (const piece of normalized.split(/\s+/)) {
        const clean = piece.replace(/^[-/&%]+|[-/&]+$/g, "");
        if (!clean || seen.has(clean)) continue;
        seen.add(clean);
        rawTokens.push(clean);
      }
      const nonStop = rawTokens.filter((t) => !GUIDE_STOPWORDS.has(t));
      return nonStop.length > 0 ? nonStop : rawTokens;
    }

    function tokenMatchesGuideField(fieldText, token, requireWordBoundary) {
      if (!fieldText || !token) return false;
      if (requireWordBoundary || token.length <= 2 || token.endsWith("%")) {
        const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const boundaryRe = new RegExp(`(?:^|\\s|[^a-z0-9])${escaped}(?=$|\\s|[^a-z0-9])`);
        return boundaryRe.test(fieldText);
      }
      return fieldText.includes(token);
    }

    const queryTokens = tokenizeGuideSearchQuery(GUIDES_SEARCH_QUERY);
    const scoredGuides = [];
    catalog.forEach((g, catalogIdx) => {
      if (SELECTED_GUIDE_TRACK !== "all" && String(g.track_id) !== String(SELECTED_GUIDE_TRACK)) {
        return;
      }
      if (queryTokens.length === 0) {
        scoredGuides.push({ guide: g, matchedCount: 0, totalTokens: 0, fieldScore: 0, catalogIdx });
        return;
      }
      const titleLower = String(g.title || "")
        .toLowerCase()
        .replace(/(\d),(?=\d)/g, "$1")
        .replace(/(\d+)\(([a-z])\)/g, "$1$2");
      const headingsLower = String(g.headings_text || "")
        .toLowerCase()
        .replace(/(\d),(?=\d)/g, "$1");
      const summaryLower = String(g.summary || "")
        .toLowerCase()
        .replace(/(\d),(?=\d)/g, "$1")
        .replace(/(\d+)\(([a-z])\)/g, "$1$2");
      const trackLower = String(
        g.track_title || trackTitleById.get(String(g.track_id)) || ""
      ).toLowerCase();
      const kwsLower = Array.isArray(g.keywords) ? g.keywords.join(" ").toLowerCase() : "";
      const termsLower = String(g.search_terms || "").toLowerCase();

      let matchedCount = 0;
      let fieldScore = 0;
      for (const tok of queryTokens) {
        const inTitle = tokenMatchesGuideField(titleLower, tok, false);
        const inHeadings = tokenMatchesGuideField(headingsLower, tok, false);
        const inKws = tokenMatchesGuideField(kwsLower, tok, false);
        const inSummary = tokenMatchesGuideField(summaryLower, tok, false);
        const inTrack = tokenMatchesGuideField(trackLower, tok, false);
        const inTerms = tokenMatchesGuideField(termsLower, tok, tok.length <= 2);

        if (inTitle || inHeadings || inKws || inSummary || inTrack || inTerms) {
          matchedCount += 1;
          if (inTitle) fieldScore += 8;
          if (inHeadings || inKws) fieldScore += 5;
          if (inSummary || inTrack) fieldScore += 3;
          if (inTerms) fieldScore += 1;
        }
      }
      if (matchedCount > 0) {
        scoredGuides.push({
          guide: g,
          matchedCount,
          totalTokens: queryTokens.length,
          fieldScore,
          catalogIdx,
        });
      }
    });

    if (queryTokens.length > 0) {
      scoredGuides.sort(
        (a, b) =>
          b.matchedCount - a.matchedCount ||
          b.fieldScore - a.fieldScore ||
          a.catalogIdx - b.catalogIdx
      );
    }

    const filtered = scoredGuides;
    const isAllSelected = SELECTED_GUIDE_TRACK === "all";

    const trackPillsHtml = [
      `<button type="button" class="stage-pill ${
        isAllSelected ? "active is-active" : ""
      }" aria-pressed="${isAllSelected ? "true" : "false"}" data-guide-track="all">All tracks (${
        catalog.length
      })</button>`,
    ]
      .concat(
        tracks.map((tr) => {
          const trId = String(tr.track_id || tr.id || "");
          const trTitle = String(tr.track_title || tr.title || trId);
          const cnt = (guidesByTrack.get(trId) || []).length;
          const isSel = String(SELECTED_GUIDE_TRACK) === trId;
          return `<button type="button" class="stage-pill ${
            isSel ? "active is-active" : ""
          }" aria-pressed="${isSel ? "true" : "false"}" data-guide-track="${escapeHtml(
            trId
          )}">${escapeHtml(trTitle)} (${cnt})</button>`;
        })
      )
      .join("");

    const activeTrackLabel = !isAllSelected
      ? trackTitleById.get(String(SELECTED_GUIDE_TRACK)) || String(SELECTED_GUIDE_TRACK)
      : "";
    const hasActiveFilter = !isAllSelected || queryTokens.length > 0;
    const filterSummaryParts = [];
    if (!isAllSelected) {
      filterSummaryParts.push(`Topic: <strong>${escapeHtml(activeTrackLabel)}</strong>`);
    }
    if (queryTokens.length > 0) {
      filterSummaryParts.push(
        `Keywords: <strong>"${escapeHtml(String(GUIDES_SEARCH_QUERY || "").trim())}"</strong>`
      );
    }
    const activeFilterBarHtml = hasActiveFilter
      ? `<div class="guides-active-filter-bar" role="status">
          <span>Showing <strong>${filtered.length}</strong> of ${
          catalog.length
        } guides · ${filterSummaryParts.join(" · ")}</span>
          <button type="button" class="btn btn-sm" data-guide-track="all" data-clear-guide-search="true">Clear filter · Show all (${
            catalog.length
          })</button>
        </div>`
      : "";

    const renderGuideCardHtml = (entry, { showTrackBadge }) => {
      const g = entry.guide || entry;
      const tid = String(g.track_id || "");
      const tLbl = String(g.track_title || "").trim() || trackTitleById.get(tid) || "Guide";
      const siblings = guidesByTrack.get(tid) || [];
      const sibIdx = siblings.findIndex((s) => String(s.slug) === String(g.slug));
      const partNum = sibIdx >= 0 ? sibIdx + 1 : Number(g.order || 1);
      const partBadgeHtml =
        siblings.length > 0
          ? `<span class="guide-part-badge">Part ${partNum} of ${siblings.length}</span>`
          : "";
      const trackBadgeHtml = showTrackBadge
        ? `<span class="freshness-badge">${escapeHtml(tLbl)}</span>`
        : "";
      const cCnt = Number(g.chart_count || 0);
      const hitBadgeHtml =
        entry.totalTokens > 1
          ? `<span class="badge-muted">Matched ${entry.matchedCount}/${entry.totalTokens} keywords</span>`
          : "";
      return `
        <article class="guide-catalog-card" data-guide-card="${escapeHtml(g.slug)}">
          <div>
            <div class="guide-card-top">
              <span class="guide-card-badges">${partBadgeHtml}${trackBadgeHtml}${hitBadgeHtml}</span>
              <span class="field-hint">${Number(g.reading_minutes || 5)} min read${
        cCnt > 0 ? ` · ${cCnt} chart${cCnt === 1 ? "" : "s"}` : ""
      }</span>
            </div>
            <h3 style="margin-top:0.45rem;">${escapeHtml(g.title)}</h3>
            <p class="guide-card-summary" style="margin-top:0.35rem;">${escapeHtml(g.summary)}</p>
          </div>
          <div class="guide-card-footer">
            <button type="button" class="btn btn-primary btn-sm" data-open-guide="${escapeHtml(
              g.slug
            )}">Read guide →</button>
          </div>
        </article>`;
    };

    let cardsHtml = "";
    if (catalog.length === 0) {
      cardsHtml = `<div class="guides-empty-state"><p>No guides are loaded in this workspace yet. Check back once guide content packs are added.</p></div>`;
    } else if (filtered.length === 0) {
      cardsHtml = `<div class="guides-empty-state"><p>No guides match your current track or search filter.</p></div>`;
    } else if (queryTokens.length > 0) {
      cardsHtml = `<div class="guides-catalog-grid">${filtered
        .map((entry) => renderGuideCardHtml(entry, { showTrackBadge: true }))
        .join("")}</div>`;
    } else {
      const groupedTrackIds = [];
      tracks.forEach((tr) => {
        const tid = String(tr.track_id || tr.id || "");
        if (tid && !groupedTrackIds.includes(tid)) groupedTrackIds.push(tid);
      });
      filtered.forEach((entry) => {
        const tid = String((entry.guide || entry).track_id || "");
        if (tid && !groupedTrackIds.includes(tid)) groupedTrackIds.push(tid);
      });
      cardsHtml = `<div class="guide-track-sections">${groupedTrackIds
        .map((tid) => {
          const sectionEntries = filtered.filter(
            (entry) => String((entry.guide || entry).track_id || "") === tid
          );
          if (sectionEntries.length === 0) return "";
          const tTitle =
            trackTitleById.get(tid) ||
            String((sectionEntries[0].guide || sectionEntries[0]).track_title || tid);
          const tOrder = trackOrderById.get(tid) || 1;
          const tDesc = GUIDE_TRACK_DESCRIPTIONS[tid] || "";
          const totalMins = sectionEntries.reduce(
            (acc, entry) => acc + Number((entry.guide || entry).reading_minutes || 5),
            0
          );
          return `
            <section class="guide-track-section" data-guide-track-section="${escapeHtml(tid)}">
              <div class="guide-track-section-header">
                <div>
                  <h3>Track ${tOrder} · ${escapeHtml(tTitle)}</h3>
                  ${tDesc ? `<p class="field-hint">${escapeHtml(tDesc)}</p>` : ""}
                </div>
                <span class="badge-muted">${sectionEntries.length} guide${
            sectionEntries.length === 1 ? "" : "s"
          } · ${totalMins} min total</span>
              </div>
              <div class="guides-catalog-grid">${sectionEntries
                .map((entry) => renderGuideCardHtml(entry, { showTrackBadge: false }))
                .join("")}</div>
            </section>`;
        })
        .join("")}</div>`;
    }

    panel.innerHTML = `
      <article class="widget-card is-wide guides-library-card">
        <header>
          <div>
            <h2>Financial Guides</h2>
            <p class="field-hint">Plain-English guides organized into 4 progressive tracks with interactive historical charts on saving, safe withdrawal rates, Roth conversions, healthcare, diversification, and trend rules.</p>
          </div>
        </header>
        <search class="guides-filter-bar" aria-label="Filter financial guides">
          <div class="guides-track-pills" role="group" aria-label="Guide topic tracks">${trackPillsHtml}</div>
          <div class="guides-search-row">
            <input
              type="search"
              id="guides-search-input"
              value="${escapeHtml(GUIDES_SEARCH_QUERY)}"
              placeholder="Filter by keywords (e.g. Roth, ACA, IRMAA, TIPS, 4%, drawdown)…"
              autocorrect="off"
              autocapitalize="none"
              spellcheck="false"
              aria-label="Filter financial guides by keyword"
            >
          </div>
          ${activeFilterBarHtml}
        </search>
        ${cardsHtml}
      </article>`;
  }

  async function ensureGuidesLoadedAndRender({ wasHidden = false, fromHashChange = false } = {}) {
    if (GUIDES_CATALOG === null) {
      if (!GUIDES_CATALOG_INFLIGHT) {
        GUIDES_CATALOG_INFLIGHT = (async () => {
          try {
            const res = await apiRequest("/api/guides");
            GUIDES_TRACKS = Array.isArray(res?.tracks) ? res.tracks : [];
            GUIDES_CATALOG = Array.isArray(res?.guides) ? res.guides : [];
          } catch (err) {
            GUIDES_TRACKS = [];
            GUIDES_CATALOG = [];
            showNotice(`Could not load guides catalog: ${err.message}`, true);
          } finally {
            GUIDES_CATALOG_INFLIGHT = null;
          }
        })();
      }
      await GUIDES_CATALOG_INFLIGHT;
    }
    const rawHash = typeof window !== "undefined" ? window.location.hash || "" : "";
    const hashSlug = guideSlugFromHash(rawHash);
    const panel = document.getElementById("guides-panel");

    if (hashSlug === INVALID_GUIDE_SLUG) {
      GUIDE_LOAD_SEQ += 1;
      PENDING_GUIDE_SLUG = null;
      ACTIVE_GUIDE_SLUG = null;
      ACTIVE_GUIDE_DETAIL = null;
      WC.nav?.replaceHashInPlace?.("#guides");
      renderGuidesPanel();
      showNotice("Guide not found — showing all guides.", true);
      return;
    }

    if (hashSlug) {
      const mountedSlug = String(
        panel?.querySelector("[data-guide-reader]")?.getAttribute("data-guide-reader") || ""
      ).toLowerCase();
      const alreadyMounted =
        ACTIVE_GUIDE_SLUG === hashSlug &&
        ACTIVE_GUIDE_DETAIL &&
        String(ACTIVE_GUIDE_DETAIL.slug || "").toLowerCase() === hashSlug &&
        mountedSlug === hashSlug;
      if (alreadyMounted) {
        if (wasHidden) {
          mountGuidePlotlyCharts(ACTIVE_GUIDE_DETAIL.charts || {});
        }
        return;
      }
      if (PENDING_GUIDE_SLUG === hashSlug && GUIDE_INFLIGHT_FETCHES.has(hashSlug)) {
        await GUIDE_INFLIGHT_FETCHES.get(hashSlug);
        return;
      }
      await openGuideReaderBySlug(hashSlug, {
        updateHash: false,
        scrollTop: !fromHashChange,
        fallbackToCatalogOnError: true,
      });
      return;
    }

    const wasReadingGuide = Boolean(ACTIVE_GUIDE_SLUG || ACTIVE_GUIDE_DETAIL);
    GUIDE_LOAD_SEQ += 1;
    PENDING_GUIDE_SLUG = null;
    ACTIVE_GUIDE_SLUG = null;
    ACTIVE_GUIDE_DETAIL = null;
    if (!wasReadingGuide && fromHashChange && panel?.querySelector("#guides-search-input")) {
      return;
    }
    renderGuidesPanel();
    if (wasReadingGuide) {
      restoreCatalogScrollPosition();
    }
  }

  function closeGuideReader({ updateHash = true } = {}) {
    GUIDE_LOAD_SEQ += 1;
    PENDING_GUIDE_SLUG = null;
    const wasReading = Boolean(ACTIVE_GUIDE_SLUG || ACTIVE_GUIDE_DETAIL);
    ACTIVE_GUIDE_SLUG = null;
    ACTIVE_GUIDE_DETAIL = null;
    if (updateHash && typeof window !== "undefined" && window.location.hash !== "#guides") {
      window.location.hash = "#guides";
    }
    renderGuidesPanel();
    if (wasReading) {
      restoreCatalogScrollPosition();
    }
  }

  async function openGuideReaderBySlug(
    slug,
    {
      updateHash = true,
      replaceHash = false,
      scrollTop = true,
      anchor = "",
      fallbackToCatalogOnError = false,
    } = {}
  ) {
    const cleanSlug = String(slug || "").trim().toLowerCase();
    const cleanAnchor = String(anchor || "").trim().toLowerCase();
    if (!cleanSlug) return false;
    const panel = document.getElementById("guides-panel");
    if (
      !ACTIVE_GUIDE_SLUG &&
      typeof window !== "undefined" &&
      panel &&
      !panel.hidden &&
      panel.querySelector("#guides-search-input")
    ) {
      SAVED_CATALOG_SCROLL_Y = Math.max(0, Number(window.scrollY || 0));
    }
    const loadSeq = ++GUIDE_LOAD_SEQ;
    const applyDetail = (detail) => {
      if (loadSeq !== GUIDE_LOAD_SEQ) return false;
      if (WC.state.activeTab !== "guides" || WC.state.activeLegalSlug) return false;
      PENDING_GUIDE_SLUG = null;
      ACTIVE_GUIDE_SLUG = cleanSlug;
      ACTIVE_GUIDE_DETAIL = detail;
      const targetHash = `#guides/${encodeURIComponent(cleanSlug)}`;
      if (replaceHash) {
        WC.nav?.replaceHashInPlace?.(targetHash);
      } else if (updateHash && typeof window !== "undefined" && window.location.hash !== targetHash) {
        window.location.hash = targetHash;
      }
      renderGuidesPanel();
      if (cleanAnchor) {
        scrollGuideReaderToAnchor(cleanAnchor);
      } else if (scrollTop) {
        scrollGuideReaderToTop();
      }
      return true;
    };

    const cached = GUIDE_DETAILS_CACHE.get(cleanSlug);
    if (cached) {
      return applyDetail(cached);
    }

    PENDING_GUIDE_SLUG = cleanSlug;
    let fetchPromise = GUIDE_INFLIGHT_FETCHES.get(cleanSlug);
    if (!fetchPromise) {
      fetchPromise = (async () => {
        let fetched = null;
        await withGlobalBusy("Opening guide…", async () => {
          fetched = await apiRequest(`/api/guides/${encodeURIComponent(cleanSlug)}`);
        });
        if (fetched && typeof fetched === "object") {
          GUIDE_DETAILS_CACHE.set(cleanSlug, fetched);
        }
        return fetched;
      })().finally(() => {
        GUIDE_INFLIGHT_FETCHES.delete(cleanSlug);
        if (PENDING_GUIDE_SLUG === cleanSlug) {
          PENDING_GUIDE_SLUG = null;
        }
      });
      GUIDE_INFLIGHT_FETCHES.set(cleanSlug, fetchPromise);
    }

    try {
      const detail = await fetchPromise;
      if (detail && typeof detail === "object") {
        return applyDetail(detail);
      }
    } catch (err) {
      if (loadSeq !== GUIDE_LOAD_SEQ) return false;
      if (fallbackToCatalogOnError) {
        ACTIVE_GUIDE_SLUG = null;
        ACTIVE_GUIDE_DETAIL = null;
        WC.nav?.replaceHashInPlace?.("#guides");
        renderGuidesPanel();
        showNotice("Guide not found — showing all guides.", true);
        return false;
      }
      throw err;
    }
    return false;
  }

  async function switchActiveDatafileBySlug(slug) {
    const cleanSlug = String(slug || "").trim();
    if (!cleanSlug || cleanSlug === WC.state.datafileSlug) return true;
    if ((await flushPendingTabsSaveOnly()) === false) return false;
    await withGlobalBusy("Switching data file…", async () => {
      const res = await apiRequest("/api/datafiles/switch", {
        method: "POST",
        body: JSON.stringify({ slug: cleanSlug }),
      });
      WC.ui.resetLoadedDatafileUiState();
      await refreshDashboardPayload({ resetDirtyForms: true });
      const activeName = res?.active_display_name || cleanSlug;
      showNotice(`Switched to data file "${activeName}".`, false);
    });
    return true;
  }

  let SAMPLES_CATALOG_CACHE = null;

  function resolveSampleDatafileSlug(sampleName) {
    const clean = String(sampleName || "demo_data").trim();
    return clean === "demo_data" || clean === "demo" ? "demo_household" : `demo_${clean}`;
  }

  function renderSamplePickerCards(samples) {
    const listEl = document.getElementById("sample-picker-list");
    if (!listEl) return;
    const items = Array.isArray(samples) ? samples : [];
    if (items.length === 0) {
      listEl.innerHTML = `<p class="field-hint">No sample household scenarios are available.</p>`;
      return;
    }

    const df = WC.state.payload?.datafiles || {};
    const activeSlug = String(df.active_slug || WC.state.datafileSlug || "");
    const existingSlugs = new Set(
      (Array.isArray(df.files) ? df.files : []).map((f) => String(f.slug || ""))
    );

    listEl.innerHTML = items
      .map((s) => {
        const sampleKey = String(s.name || "");
        const targetSlug = resolveSampleDatafileSlug(sampleKey);
        const isActive = Boolean(activeSlug && activeSlug === targetSlug);
        const isLoaded = existingSlugs.has(targetSlug);
        const stageBadge = String(s.stage_badge || "").trim();
        const title = String(s.title || s.display_name || sampleKey);
        const hhSummary = String(s.household_summary || "").trim();
        const nwSummary = String(s.net_worth_summary || "").trim();
        const highlights = Array.isArray(s.highlights) ? s.highlights : [];
        const statusHtml = isActive
          ? `<span class="badge-green">Active</span>`
          : isLoaded
          ? `<span class="badge-muted">Loaded</span>`
          : "";
        const highlightsHtml =
          highlights.length > 0
            ? `<ul class="sample-picker-highlights">${highlights
                .map((h) => `<li>${escapeHtml(String(h))}</li>`)
                .join("")}</ul>`
            : s.description
            ? `<p class="field-hint">${escapeHtml(String(s.description))}</p>`
            : "";
        const isLoadedButInactive = isLoaded && !isActive;
        const btnLabel = isActive
          ? "Reload scenario"
          : isLoadedButInactive
          ? "Switch to loaded file →"
          : "Open scenario →";
        const sampleAction = isActive ? "reload" : isLoadedButInactive ? "switch" : "open";
        const resetBtnHtml = isLoadedButInactive
          ? `<button type="button" class="btn btn-sm" data-reset-sample="${escapeHtml(
              sampleKey
            )}">Reset to defaults</button>`
          : "";

        return `
          <article class="sample-picker-card ${
            isActive ? "is-active-sample" : ""
          }" role="listitem" data-sample-card="${escapeHtml(sampleKey)}">
            <div class="sample-picker-card-body">
              <div class="sample-picker-badges">
                ${stageBadge ? `<span class="freshness-badge">${escapeHtml(stageBadge)}</span>` : ""}
                ${statusHtml}
              </div>
              <h3 class="sample-picker-title">${escapeHtml(title)}</h3>
              ${hhSummary ? `<p class="sample-picker-meta">${escapeHtml(hhSummary)}</p>` : ""}
              ${nwSummary ? `<p class="sample-picker-nw">${escapeHtml(nwSummary)}</p>` : ""}
              ${highlightsHtml}
            </div>
            <div class="sample-picker-footer">
              <button type="button" class="btn btn-primary btn-sm" data-select-sample="${escapeHtml(
                sampleKey
              )}" data-sample-action="${sampleAction}" data-sample-slug="${escapeHtml(
          targetSlug
        )}">${escapeHtml(btnLabel)}</button>
              ${resetBtnHtml}
            </div>
          </article>`;
      })
      .join("\n");
  }

  async function openSamplePickerDialog() {
    if ((await flushPendingTabsSaveOnly()) === false) return false;
    const dialog = document.getElementById("sample-picker-dialog");
    const errBox = document.getElementById("sample-picker-error");
    if (!dialog) return false;
    if (errBox) {
      errBox.hidden = true;
      errBox.textContent = "";
    }
    if (!Array.isArray(SAMPLES_CATALOG_CACHE)) {
      const res = await apiRequest("/api/samples");
      SAMPLES_CATALOG_CACHE = Array.isArray(res?.samples) ? res.samples : [];
    }
    renderSamplePickerCards(SAMPLES_CATALOG_CACHE);
    dialog.returnValue = "";
    if (typeof dialog.showModal === "function" && !dialog.open) {
      dialog.showModal();
    }
    return true;
  }

  async function loadDemoData(sampleName = "demo_data") {
    const cleanSample =
      typeof sampleName === "string" && sampleName.trim() ? sampleName.trim() : "demo_data";
    if ((await flushPendingTabsSaveOnly()) === false) return false;
    await withGlobalBusy("Opening sample household data file…", async () => {
      const res = await apiRequest("/api/datafiles/load-demo", {
        method: "POST",
        body: JSON.stringify({ sample_name: cleanSample }),
      });
      WC.ui.resetLoadedDatafileUiState();
      await refreshDashboardPayload({ resetDirtyForms: true });
      const openedLabel = String(
        res?.active_display_name || res?.datafile?.display_name || "sample household"
      );
      showNotice(
        `Opened ${openedLabel} data file. Switch back to your own file anytime in the top bar or Settings.`,
        false
      );
    });
    return true;
  }

  function initGuidesLegalAndSamplesListeners() {
    syncFeedbackMailtoLinks();
    bindAppBarHeightObserver();
    bindMobileNavDrawer();
    document.getElementById("app-bar-datafile-select")?.addEventListener(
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

    const samplePickerDialog = document.getElementById("sample-picker-dialog");
    samplePickerDialog?.addEventListener("close", () => {
      samplePickerDialog.returnValue = "";
    });
    document.getElementById("sample-picker-list")?.addEventListener(
      "click",
      runUiAsync(async (e) => {
        if (WC.state.busyDepth > 0) return;
        const resetBtn = e.target.closest("[data-reset-sample]");
        if (resetBtn) {
          const resetSample = resetBtn.getAttribute("data-reset-sample") || "demo_data";
          if (samplePickerDialog && samplePickerDialog.open) {
            samplePickerDialog.returnValue = resetSample;
            samplePickerDialog.close();
          }
          await loadDemoData(resetSample);
          return;
        }
        const pickBtn = e.target.closest("[data-select-sample]");
        if (!pickBtn) return;
        const chosenSample = pickBtn.getAttribute("data-select-sample") || "demo_data";
        const action = pickBtn.getAttribute("data-sample-action") || "open";
        const targetSlug =
          pickBtn.getAttribute("data-sample-slug") || resolveSampleDatafileSlug(chosenSample);
        if (samplePickerDialog && samplePickerDialog.open) {
          samplePickerDialog.returnValue = chosenSample;
          samplePickerDialog.close();
        }
        if (action === "switch") {
          await switchActiveDatafileBySlug(targetSlug);
        } else {
          await loadDemoData(chosenSample);
        }
      })
    );

    const guidesPanelEl = document.getElementById("guides-panel");
    if (guidesPanelEl) {
      guidesPanelEl.addEventListener(
        "click",
        runUiAsync(async (e) => {
          if (WC.state.busyDepth > 0) return;
          const trackBtn = e.target.closest("[data-guide-track]");
          if (trackBtn) {
            SELECTED_GUIDE_TRACK = trackBtn.getAttribute("data-guide-track") || "all";
            if (trackBtn.getAttribute("data-clear-guide-search") === "true") {
              GUIDES_SEARCH_QUERY = "";
            }
            ACTIVE_GUIDE_SLUG = null;
            ACTIVE_GUIDE_DETAIL = null;
            renderGuidesPanel();
            return;
          }

          const openGuideBtn = e.target.closest("[data-open-guide]");
          if (openGuideBtn) {
            if (openGuideBtn.tagName === "A") {
              if (
                e.metaKey ||
                e.ctrlKey ||
                e.shiftKey ||
                e.altKey ||
                (typeof e.button === "number" && e.button !== 0)
              ) {
                return;
              }
              e.preventDefault();
            }
            const targetAnchor = openGuideBtn.getAttribute("data-open-guide-anchor") || "";
            await openGuideReaderBySlug(openGuideBtn.getAttribute("data-open-guide"), {
              anchor: targetAnchor,
            });
            return;
          }

          const backBtn = e.target.closest("#btn-back-to-guides");
          if (backBtn) {
            closeGuideReader({ updateHash: true });
            return;
          }
        })
      );

      guidesPanelEl.addEventListener("input", (e) => {
        if (e.target && e.target.id === "guides-search-input") {
          const pos = e.target.selectionStart;
          GUIDES_SEARCH_QUERY = e.target.value || "";
          renderGuidesPanel();
          const rebuilt = document.getElementById("guides-search-input");
          if (rebuilt && typeof rebuilt.focus === "function") {
            rebuilt.focus();
            if (typeof pos === "number" && typeof rebuilt.setSelectionRange === "function") {
              rebuilt.setSelectionRange(pos, pos);
            }
          }
        }
      });
    }

    document.addEventListener(
      "click",
      runUiAsync(async (e) => {
        const legalLink = e.target.closest("[data-legal-link]");
        if (legalLink) {
          e.preventDefault();
          await openLegalPage(legalLink.getAttribute("data-legal-link"));
          return;
        }

        const closeLegalBtn = e.target.closest("#btn-close-legal-page, [data-close-legal-page]");
        if (closeLegalBtn) {
          e.preventDefault();
          await closeLegalPage();
          return;
        }

        const retryLegalBtn = e.target.closest("[data-retry-legal-slug]");
        if (retryLegalBtn) {
          e.preventDefault();
          const retrySlug =
            retryLegalBtn.getAttribute("data-retry-legal-slug") || WC.state.activeLegalSlug;
          if (retrySlug) {
            await ensureLegalPageLoadedAndRender(retrySlug);
          }
          return;
        }

        const openGuidesTrackBtn = e.target.closest("[data-open-guides-track]");
        if (openGuidesTrackBtn) {
          closeOpenPopovers();
          const trk = openGuidesTrackBtn.getAttribute("data-open-guides-track") || "all";
          const navRes = await WC.selectAppTab("guides");
          if (navRes === false) return;
          SELECTED_GUIDE_TRACK = trk;
          GUIDES_SEARCH_QUERY = "";
          ACTIVE_GUIDE_SLUG = null;
          ACTIVE_GUIDE_DETAIL = null;
          renderGuidesPanel();
          return;
        }

        const openGuideExternalBtn = e.target.closest("[data-open-guide]");
        if (openGuideExternalBtn && !openGuideExternalBtn.closest("#guides-panel")) {
          const slug = String(openGuideExternalBtn.getAttribute("data-open-guide") || "").trim();
          if (!slug) return;
          const hostDlg = openGuideExternalBtn.closest("dialog");
          if (hostDlg && hostDlg.open && typeof hostDlg.close === "function") {
            hostDlg.close();
          }
          closeOpenPopovers();
          const prevTrack = SELECTED_GUIDE_TRACK;
          const prevQuery = GUIDES_SEARCH_QUERY;
          const prevScroll = SAVED_CATALOG_SCROLL_Y;
          SELECTED_GUIDE_TRACK = "all";
          GUIDES_SEARCH_QUERY = "";
          SAVED_CATALOG_SCROLL_Y = 0;
          const navRes = await WC.selectAppTab("guides", { updateHash: true, guideSlug: slug });
          if (navRes === false) {
            SELECTED_GUIDE_TRACK = prevTrack;
            GUIDES_SEARCH_QUERY = prevQuery;
            SAVED_CATALOG_SCROLL_Y = prevScroll;
          }
          return;
        }

        const demoBtn = e.target.closest("[data-load-demo]");
        if (demoBtn) {
          await openSamplePickerDialog();
        }
      })
    );
  }

  Object.assign(WC.guides, {
    renderPanel: renderGuidesPanel,
    ensureLoadedAndRender: ensureGuidesLoadedAndRender,
    openBySlug: openGuideReaderBySlug,
    closeReader: closeGuideReader,
    slugFromHash: (rawHash) => {
      const parsed = guideSlugFromHash(rawHash);
      return typeof parsed === "string" ? parsed : null;
    },
    mountPlotlyCharts: mountGuidePlotlyCharts,
    getActiveDetail: () => ACTIVE_GUIDE_DETAIL,
    renderMarkdownHtml,
    sanitizeSafeHref,
  });

  Object.assign(WC.legal, {
    slugs: LEGAL_SLUGS,
    openPage: openLegalPage,
    renderPanel: renderLegalPanel,
    ensureLoadedAndRender: ensureLegalPageLoadedAndRender,
    renderMarkdownHtml,
    sanitizeSafeHref,
  });

  Object.assign(WC.nav, {
    openLegalPage,
    closeLegalPage,
  });

  Object.assign(WC.ui, {
    switchActiveDatafileBySlug,
    openSamplePickerDialog,
    loadDemoData,
    detectCoarseOsFamily,
    buildZeroPiiFeedbackMailtoUrl,
    syncFeedbackMailtoLinks,
  });

  WC.registerCoreInit(initGuidesLegalAndSamplesListeners);
})();
