"""
Comprehensive Mobile / Narrow-Viewport (375px-430px) & Responsive Layout Tests.

Verifies:
1. CSS container queries (`@container widget-card`), sticky table headers inside `.table-wrapper`,
   responsive centered `<dialog>` geometries (`inset: auto; margin: auto;`, `max-inline-size: min(92vw, ...)`),
   mobile-friendly tap targets (`@media (pointer: coarse)` / `@media (max-width: 720px)`), `input[type="time"]`
   control parity, and light-theme `.tax-assumptions-panel` responsiveness.
2. Real headless Google Chrome geometry verification across `375x812` and `430x932` viewports (plus `1440x960`
   desktop sanity):
   - Zero horizontal page overflow (`document.documentElement.scrollWidth <= window.innerWidth`) across all
     7 tabs (`Overview`, `Accounts`, `Portfolios`, `Projections`, `Reports`, `Guides`, `Settings`) and all 5 life stages (`1..5`).
   - All 7 navigation tabs stay visible within the viewport (`offscreenTabs == []`).
   - Zero clipped Plotly annotations on `#decum-cone-chart`, `#portfolio-equity-chart`, and
     `#accum-wealth-cone-chart`.
   - Zero horizontal overflow inside all 12 `<dialog>` modals (`dialog.scrollWidth <= dialog.clientWidth` and
     bounding box strictly inside `[0, window.innerWidth]`), including populated tables and expanded sections.
   - Zero `[hidden]` elements rendered visible (`getComputedStyle(el).display === "none"`).
   - Mobile-friendly tap targets for buttons, selects, time/text inputs, stage pills, tabs, and dialog close icons.
   - Zero JavaScript runtime errors or unexpected HTTP 4xx/5xx responses.
"""

import json
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

import pytest
import uvicorn

import ebenezer.guides_loader as guides_loader
from ebenezer.main import app
from tests.e2e._cdp_helper import _free_port, find_chrome_binary

REPO_ROOT = Path(__file__).resolve().parent.parent

pytestmark = [pytest.mark.gui, pytest.mark.fast_non_projection_mc]


def test_css_container_queries_dialogs_and_touch_targets(
    tmp_db_path: Path, tmp_path: Path
) -> None:
    """
    Verifies responsive CSS/layout behavior in real headless Chrome across `375×812`,
    `768×1024`, and `1440×960` viewports:
      - Centered `<dialog>` (`<= min(92vw, 560px)`) and `dialog.dialog-wide` (`<= min(92vw, 920px)`)
      - Sticky `thead th` stays pinned at the top of `.table-wrapper` during vertical scroll
      - Coarse-pointer / touch tap targets `>= 44px` (`@media (pointer: coarse)`)
      - Every `[hidden]` element resolves `display === "none"`
      - `.register-date-cell` single-line `nowrap` + `tabular-nums` + `overflow-wrap: normal`
      - `.form-field` controls fill 100% width (`border-box`) while `.register-toolbar` controls size intrinsically (`auto`)
      - `T2-04`: zero clipped `<select>` labels across `375×812`, `768×1024`, and `1440×960`
      - Zero horizontal page or dialog overflow + readable `.tax-assumptions-grid` contrast
    """
    from tests.e2e._cdp_helper import (
        CdpBrowser,
        LiveAppServer,
        ViewportSpec,
        find_chrome_binary,
        find_node_binary,
    )
    from ebenezer.db.accounts_and_portfolios import create_account
    from ebenezer.db.backup_io import import_backup_dict

    if not find_chrome_binary() or not find_node_binary():
        pytest.skip("Headless Google Chrome or Node.js is not available in this environment.")

    demo_payload = json.loads(
        (REPO_ROOT / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(encoding="utf-8")
    )
    import_backup_dict(demo_payload, db_path=tmp_db_path, import_mode="replace")
    create_account("Home Mortgage", "loan", owner="person_1", db_path=tmp_db_path)

    viewports = (
        ViewportSpec(375, 812, 2.0, True),
        ViewportSpec(768, 1024, 2.0, True),
        ViewportSpec(1440, 960, 1.0, False),
    )

    server = LiveAppServer(app).start()
    browser = CdpBrowser(server.base_url, tmp_path / "chrome_issue14_behavior").start()
    try:
        browser.set_viewport(viewports[0])
        browser.goto("/#accounts")

        for vp in viewports:
            browser.set_viewport(vp)
            browser._send(
                {
                    "op": "cdp",
                    "method": "Emulation.setTouchEmulationEnabled",
                    "params": {"enabled": bool(vp.mobile)},
                }
            )
            browser._send(
                {
                    "op": "cdp",
                    "method": "Emulation.setEmulatedMedia",
                    "params": {
                        "features": [
                            {"name": "pointer", "value": "coarse" if vp.mobile else "fine"}
                        ]
                    },
                }
            )

            browser.navigate_tab("accounts")
            vp_report = browser.eval_js(
                f"""(async () => {{
                    const vpW = {vp.width};
                    const isCoarse = {str(bool(vp.mobile)).lower()};
                    const pointerMatches = window.matchMedia("(pointer: coarse)").matches;
                    const pageOverflow = document.documentElement.scrollWidth - window.innerWidth;

                    // 1. [hidden] -> display: none
                    const hiddenLeaks = Array.from(document.querySelectorAll("[hidden]"))
                        .filter((el) => getComputedStyle(el).display !== "none")
                        .map((el) => el.id || el.tagName);

                    // 2. Named widget-card container query host
                    const firstCard = document.querySelector("article.widget-card");
                    const containerName = firstCard ? getComputedStyle(firstCard).containerName : "";
                    const cardOverflow = firstCard ? (firstCard.scrollWidth - firstCard.clientWidth) : 0;

                    // 3. Sticky thead th stays pinned on vertical scroll inside .table-wrapper
                    const regTable = document.getElementById("register-tx-tbody")?.closest("table.data-table");
                    const wrap = regTable ? regTable.closest(".table-wrapper") : null;
                    const th = regTable ? regTable.querySelector("thead th") : null;
                    let stickyOk = false;
                    if (wrap && th) {{
                        const prevMaxB = wrap.style.maxBlockSize;
                        const prevOvY = wrap.style.overflowY;
                        wrap.style.maxBlockSize = "140px";
                        wrap.style.overflowY = "auto";
                        wrap.scrollTop = 0;
                        const pos = getComputedStyle(th).position;
                        const topBefore = th.getBoundingClientRect().top;
                        wrap.scrollTop = 120;
                        const scrolled = wrap.scrollTop;
                        const topAfter = th.getBoundingClientRect().top;
                        stickyOk = (
                            pos === "sticky" &&
                            scrolled >= 20 &&
                            Math.abs(topAfter - topBefore) <= 2.0
                        );
                        wrap.scrollTop = 0;
                        wrap.style.maxBlockSize = prevMaxB;
                        wrap.style.overflowY = prevOvY;
                    }}

                    // 4. .register-date-cell single-line nowrap & tabular-nums
                    const dateCells = Array.from(document.querySelectorAll("#register-tx-tbody .register-date-cell"));
                    const badDates = [];
                    dateCells.forEach((c) => {{
                        const cs = getComputedStyle(c);
                        const rng = document.createRange();
                        rng.selectNodeContents(c);
                        const rects = rng.getClientRects();
                        if (
                            cs.whiteSpace !== "nowrap" ||
                            !cs.fontVariantNumeric.includes("tabular-nums") ||
                            rects.length !== 1
                        ) {{
                            badDates.push({{
                                text: c.textContent.trim(),
                                ws: cs.whiteSpace,
                                fvn: cs.fontVariantNumeric,
                                rects: rects.length,
                            }});
                        }}
                    }});

                    // 5. Toolbar intrinsic width vs .form-field 100% border-box width + dialog width bounds
                    const toolbar = document.querySelector(".register-toolbar");
                    const tbCtrl = toolbar
                        ? toolbar.querySelector('select, input:not([type="checkbox"]):not([type="radio"])')
                        : null;
                    const toolbarAutoOk = Boolean(
                        toolbar && tbCtrl && (
                            vpW <= 580 ||
                            tbCtrl.getBoundingClientRect().width < toolbar.getBoundingClientRect().width * 0.85
                        )
                    );

                    const regDlg = document.getElementById("account-add-dialog");
                    regDlg.showModal();
                    const regRect = regDlg.getBoundingClientRect();
                    const regMaxAllowed = Math.min(0.92 * vpW, 560) + 2.0;
                    const regCentered = (
                        regRect.left >= -1.0 &&
                        regRect.right <= vpW + 1.0
                    );
                    const regOverflow = regDlg.scrollWidth - regDlg.clientWidth;
                    const ff = regDlg.querySelector(".form-field");
                    const ffCtrl = ff ? ff.querySelector(":scope > input, :scope > select") : null;
                    const formFieldFullWidthOk = Boolean(
                        ff && ffCtrl &&
                        getComputedStyle(ffCtrl).boxSizing === "border-box" &&
                        Math.abs(ffCtrl.getBoundingClientRect().width - ff.getBoundingClientRect().width) <= 2.5
                    );
                    const undersizedTapTargets = [];
                    if (isCoarse) {{
                        const closeIcon = regDlg.querySelector(".dialog-close-icon");
                        if (!closeIcon || closeIcon.getBoundingClientRect().height < 43.5) {{
                            undersizedTapTargets.push({{
                                sel: "#account-add-dialog .dialog-close-icon",
                                height: closeIcon ? closeIcon.getBoundingClientRect().height : 0,
                            }});
                        }}
                        for (const ctrlSel of [
                            "#btn-submit-account-dialog",
                            "#acct-add-name",
                            "#acct-add-type",
                            "#btn-add-register-entry",
                            vpW <= 720 ? "#btn-mobile-menu" : "#btn-app-freshness",
                        ]) {{
                            const cEl = document.querySelector(ctrlSel);
                            if (!cEl || cEl.getBoundingClientRect().height < 39.5) {{
                                undersizedTapTargets.push({{ sel: ctrlSel, height: cEl ? cEl.getBoundingClientRect().height : 0 }});
                            }}
                        }}
                    }}
                    regDlg.close();
                    const navDrawer = document.getElementById("app-mobile-nav-panel");
                    const openedDrawerForCheck = Boolean(
                        isCoarse && vpW <= 720 && navDrawer && typeof navDrawer.showPopover === "function" && !navDrawer.matches(":popover-open")
                    );
                    if (openedDrawerForCheck) {{
                        navDrawer.showPopover();
                        const freshBtn = document.querySelector("#btn-app-freshness");
                        if (!freshBtn || freshBtn.getBoundingClientRect().height < 39.5) {{
                            undersizedTapTargets.push({{
                                sel: "#btn-app-freshness",
                                height: freshBtn ? freshBtn.getBoundingClientRect().height : 0,
                            }});
                        }}
                        navDrawer.hidePopover();
                    }}

                    await window.WC.modals.openEbenezerCsvMapper({{
                        accountId: 0,
                        filename: "check.csv",
                        initialMode: "paste",
                    }});
                    const wideDlg = document.getElementById("csv-mapper-dialog");
                    const wideClientW = document.documentElement.clientWidth;
                    const wideRect = wideDlg.getBoundingClientRect();
                    const wideMaxAllowed = Math.min(0.92 * vpW, 920) + 2.0;
                    const wideCentered = (
                        wideRect.left >= -1.0 &&
                        wideRect.right <= vpW + 1.0
                    );
                    const wideOverflow = wideDlg.scrollWidth - wideDlg.clientWidth;

                    // 6. T2-04 <select> clipping check across #app-bar-datafile-select, #register-account-filter, #csv-mapper-account
                    const ctx = document.createElement("canvas").getContext("2d");
                    const checkSelectUnclipped = (sel) => {{
                        if (!sel) return "missing";
                        const opt = sel.options[sel.selectedIndex];
                        if (!opt || !opt.text) return null;
                        const cs = getComputedStyle(sel);
                        ctx.font = cs.font || (cs.fontWeight + " " + cs.fontSize + " " + cs.fontFamily);
                        const tw = ctx.measureText(opt.text.trim()).width;
                        const avail = sel.clientWidth - (parseFloat(cs.paddingLeft) || 0) - (parseFloat(cs.paddingRight) || 0) - 14;
                        return tw > avail + 2.5 ? {{ id: sel.id, text: opt.text.trim(), tw, avail }} : null;
                    }};
                    const csvClip = checkSelectUnclipped(document.getElementById("csv-mapper-account"));
                    wideDlg.close();

                    const dfSel = document.getElementById("app-bar-datafile-select");
                    const wasDfHidden = dfSel ? dfSel.hidden : true;
                    const prevDfHtml = dfSel ? dfSel.innerHTML : "";
                    if (dfSel) {{
                        dfSel.innerHTML = '<option value="demo" selected>Demo: Medicare &amp; Spousal SS</option>';
                        dfSel.hidden = false;
                    }}
                    const regAcctSel = document.getElementById("register-account-filter");
                    const prevRegVal = regAcctSel ? regAcctSel.value : "";
                    if (regAcctSel) {{
                        const mOpt = Array.from(regAcctSel.options).find((o) => (o.textContent || "").includes("Home Mortgage"));
                        if (mOpt) regAcctSel.value = mOpt.value;
                    }}
                    if (openedDrawerForCheck && navDrawer) navDrawer.showPopover();
                    const dfClip = checkSelectUnclipped(dfSel);
                    if (openedDrawerForCheck && navDrawer && navDrawer.matches(":popover-open")) navDrawer.hidePopover();
                    const regClip = checkSelectUnclipped(regAcctSel);
                    if (dfSel) {{
                        dfSel.innerHTML = prevDfHtml;
                        dfSel.hidden = wasDfHidden;
                    }}
                    if (regAcctSel) regAcctSel.value = prevRegVal;

                    return {{
                        pointerMatches,
                        pageOverflow,
                        hiddenLeaks,
                        containerName,
                        cardOverflow,
                        stickyOk,
                        dateCellCount: dateCells.length,
                        badDates,
                        toolbarAutoOk,
                        regWidth: regRect.width,
                        regMaxAllowed,
                        regCentered,
                        regOverflow,
                        formFieldFullWidthOk,
                        wideWidth: wideRect.width,
                        wideMaxAllowed,
                        wideCentered,
                        wideOverflow,
                        selectClips: [csvClip, dfClip, regClip].filter(Boolean),
                        undersizedTapTargets,
                    }};
                }})()""",
                await_promise=True,
            )
            assert vp_report["pointerMatches"] is bool(vp.mobile), f"Pointer media mismatch at {vp}: {vp_report}"
            assert vp_report["pageOverflow"] <= 0, f"Horizontal page overflow at {vp}: {vp_report}"
            assert vp_report["hiddenLeaks"] == [], f"[hidden] leak at {vp}: {vp_report}"
            assert "widget-card" in vp_report["containerName"], f"Missing container-name at {vp}: {vp_report}"
            assert vp_report["cardOverflow"] <= 1, f"Card overflow at {vp}: {vp_report}"
            assert vp_report["stickyOk"] is True, f"Sticky thead th failed on scroll at {vp}: {vp_report}"
            assert vp_report["dateCellCount"] > 0 and vp_report["badDates"] == [], f"Date cell wrap at {vp}: {vp_report}"
            assert vp_report["toolbarAutoOk"] is True, f"Toolbar intrinsic sizing failed at {vp}: {vp_report}"
            assert vp_report["regWidth"] <= vp_report["regMaxAllowed"], f"Dialog too wide at {vp}: {vp_report}"
            assert vp_report["regCentered"] is True and vp_report["regOverflow"] <= 1, f"Dialog geometry at {vp}: {vp_report}"
            assert vp_report["formFieldFullWidthOk"] is True, f"Form field 100% width failed at {vp}: {vp_report}"
            assert vp_report["wideWidth"] <= vp_report["wideMaxAllowed"], f"Wide dialog too wide at {vp}: {vp_report}"
            assert vp_report["wideCentered"] is True and vp_report["wideOverflow"] <= 1, f"Wide dialog geometry at {vp}: {vp_report}"
            assert vp_report["selectClips"] == [], f"T2-04 clipped selects at {vp}: {vp_report['selectClips']}"
            assert vp_report["undersizedTapTargets"] == [], f"Tap targets < 44px at {vp}: {vp_report}"

        # Verify Projections tax-assumptions light-theme contrast & responsive Plotly resize
        browser.set_viewport(ViewportSpec(1440, 960, 1.0, False))
        browser.navigate_tab("projections")
        browser.set_viewport(ViewportSpec(375, 812, 2.0, True))
        proj_check = browser.eval_js(
            """(async () => {
                await new Promise((r) => setTimeout(r, 250));
                const panel = document.querySelector(".tax-assumptions-panel, .tax-assumptions-grid");
                const panelColor = panel ? getComputedStyle(panel).color : "";
                const host = document.getElementById("decum-cone-chart") || document.querySelector(".plotly-chart-host");
                const svg = host ? host.querySelector("svg.main-svg") : null;
                const svgFitsHost = Boolean(
                    host && svg && svg.getBoundingClientRect().width <= host.getBoundingClientRect().width + 2
                );
                return { panelColor, svgFitsHost, overflow: document.documentElement.scrollWidth - window.innerWidth };
            })()""",
            await_promise=True,
        )
        assert proj_check["panelColor"] != "rgb(248, 250, 252)", f"Light-theme white-on-white text: {proj_check}"
        assert proj_check["svgFitsHost"] is True, f"Plotly SVG overflowed host after resize: {proj_check}"
        assert proj_check["overflow"] <= 0
        browser.assert_clean("issue_14_behavior_checks")
    finally:
        browser.close()
        server.stop()


def test_cssom_color_token_hygiene_and_cascade_breakpoints(
    tmp_db_path: Path, tmp_path: Path
) -> None:
    """
    Headless Chrome CSSOM + computed-style gate (User Decision 2):
      1. Walks `document.styleSheets` recursively:
         - Outside `:root` / `:where(:root)`, any color-valued declaration containing raw `#hex`,
           `rgb(...)`, `rgba(...)`, `hsl(...)`, `hsla(...)`, `oklch(...)`, or `color(...)` without
           `var(` is flagged as a violation (with a temporary synthetic `<style>` canary self-check).
         - Zero declarations use `100vw`.
         - Every `var(--eb-*)` token referenced in any rule resolves to a non-empty value on `:root`.
      2. Verifies live cascade breakpoint transitions across `859×900` vs `860×900`
         (`.accum-dual-grid` 1 column vs 2 columns) and `720×900` vs `721×900`
         (`.app-bar-inner` `flex-wrap: wrap` + `.app-tabs` `order: 3` vs `nowrap` + `order: 0`).
    """
    from tests.e2e._cdp_helper import (
        DESKTOP_VIEWPORT,
        CdpBrowser,
        LiveAppServer,
        ViewportSpec,
        find_chrome_binary,
        find_node_binary,
    )
    from ebenezer.db.backup_io import import_backup_dict
    from ebenezer.db.profile_and_quotes import update_user_profile
    from ebenezer.viz_config import CASH_FLOW_TOKENS

    if not find_chrome_binary() or not find_node_binary():
        pytest.skip("Headless Google Chrome or Node.js is not available in this environment.")

    assert "external_retirement_contributions" in CASH_FLOW_TOKENS

    demo_payload = json.loads(
        (REPO_ROOT / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(encoding="utf-8")
    )
    import_backup_dict(demo_payload, db_path=tmp_db_path, import_mode="replace")
    update_user_profile({"stage_override": 1}, db_path=tmp_db_path)

    server = LiveAppServer(app).start()
    browser = CdpBrowser(server.base_url, tmp_path / "chrome_cssom_hygiene").start()
    try:
        browser.set_viewport(DESKTOP_VIEWPORT)
        browser.goto("/#projections")

        cssom_audit = browser.eval_js(
            r"""(() => {
                const splitDeclarations = (cssText) => {
                    const out = [];
                    let depth = 0;
                    let cur = "";
                    for (let i = 0; i < cssText.length; i++) {
                        const ch = cssText[i];
                        if (ch === "(") depth++;
                        else if (ch === ")" && depth > 0) depth--;
                        if (ch === ";" && depth === 0) {
                            if (cur.trim()) out.push(cur.trim());
                            cur = "";
                        } else {
                            cur += ch;
                        }
                    }
                    if (cur.trim()) out.push(cur.trim());
                    return out;
                };

                const rawColorRe = /#[0-9a-fA-F]{3,8}\b|\b(?:rgb|rgba|hsl|hsla|oklch|oklab|lch|lab|hwb|color)\s*\(/i;
                const wcVarRe = /var\(\s*(--eb-[a-z0-9-]+)/gi;

                const scanAllStyleSheets = () => {
                    const rawColorViolations = [];
                    const vw100Violations = [];
                    const usedWcVars = new Set();
                    let styleRuleCount = 0;

                    const visitRules = (rules, sheetHref) => {
                        if (!rules) return;
                        for (const rule of Array.from(rules)) {
                            if (rule.style && typeof rule.selectorText === "string") {
                                styleRuleCount++;
                                const sel = rule.selectorText.trim();
                                const cssText = rule.style.cssText || "";
                                if (/\b100vw\b/i.test(cssText)) {
                                    vw100Violations.push(`${sel}: ${cssText}`);
                                }
                                let m;
                                wcVarRe.lastIndex = 0;
                                while ((m = wcVarRe.exec(cssText)) !== null) {
                                    usedWcVars.add(m[1]);
                                }
                                const isRootRule = (sel === ":root" || sel === ":where(:root)");
                                if (!isRootRule) {
                                    for (const decl of splitDeclarations(cssText)) {
                                        const colonIdx = decl.indexOf(":");
                                        if (colonIdx === -1) continue;
                                        const prop = decl.slice(0, colonIdx).trim();
                                        const val = decl.slice(colonIdx + 1).trim();
                                        if (!/mask/i.test(prop) && rawColorRe.test(val)) {
                                            rawColorViolations.push(`${sheetHref} :: ${sel} { ${prop}: ${val} }`);
                                        }
                                    }
                                }
                            }
                            if (rule.cssRules) {
                                visitRules(rule.cssRules, sheetHref);
                            }
                        }
                    };

                    for (const sheet of Array.from(document.styleSheets)) {
                        const ownerId = String(sheet.ownerNode?.id || "");
                        if (ownerId.startsWith("plotly.js-style")) continue;
                        const label = sheet.href ? new URL(sheet.href).pathname : (ownerId || "<inline>");
                        visitRules(sheet.cssRules, label);
                    }

                    const rootCs = getComputedStyle(document.documentElement);
                    const unresolvedWcVars = Array.from(usedWcVars)
                        .filter((tok) => rootCs.getPropertyValue(tok).trim() === "")
                        .sort();

                    return {
                        styleRuleCount,
                        usedWcVarCount: usedWcVars.size,
                        rawColorViolations,
                        vw100Violations,
                        unresolvedWcVars,
                    };
                };

                const cleanScan = scanAllStyleSheets();

                // Positive canary self-check: inject a temporary raw-hex + rgba + undefined --eb-* rule
                const canaryStyle = document.createElement("style");
                canaryStyle.textContent = ".eb-cssom-canary { color: #123456; background-color: rgba(9, 8, 7, 0.4); border-color: var(--eb-nonexistent-canary-token); }";
                document.head.appendChild(canaryStyle);
                let canaryScan;
                try {
                    canaryScan = scanAllStyleSheets();
                } finally {
                    canaryStyle.remove();
                }

                return { cleanScan, canaryScan };
            })()"""
        )
        clean = cssom_audit["cleanScan"]
        canary = cssom_audit["canaryScan"]
        assert clean["styleRuleCount"] >= 150, f"Expected full stylesheet parse, got {clean}"
        assert clean["usedWcVarCount"] >= 20, f"Expected --eb-* custom property usage, got {clean}"
        assert clean["rawColorViolations"] == [], "Raw color declarations outside :root/:where(:root):\n" + "\n".join(
            clean["rawColorViolations"]
        )
        assert clean["vw100Violations"] == [], f"100vw declarations found: {clean['vw100Violations']}"
        assert clean["unresolvedWcVars"] == [], f"Undefined --eb-* tokens on :root: {clean['unresolvedWcVars']}"
        assert len(canary["rawColorViolations"]) == 2
        assert canary["unresolvedWcVars"] == ["--eb-nonexistent-canary-token"]

        # Cascade breakpoint checks: 860px vs 859px (.accum-dual-grid) and 721px vs 720px (.app-main / .widget-card)
        def _measure_cascade(width: int) -> dict:
            browser.set_viewport(ViewportSpec(width, 900, 1.0, False))
            return browser.eval_js(
                """(() => {
                    const dual = document.querySelector(".accum-dual-grid");
                    const dualCols = dual
                        ? getComputedStyle(dual).gridTemplateColumns.trim().split(/\\s+/).filter(Boolean).length
                        : 0;
                    const appMain = document.querySelector(".app-main");
                    const card = document.querySelector("article.widget-card");
                    return {
                        dualCols,
                        appMainPadLeft: appMain ? parseFloat(getComputedStyle(appMain).paddingLeft) : 0,
                        cardPadTop: card ? parseFloat(getComputedStyle(card).paddingTop) : 0,
                    };
                })()"""
            )

        at_860 = _measure_cascade(860)
        at_859 = _measure_cascade(859)
        assert at_860["dualCols"] == 2, f"Expected 2-column .accum-dual-grid at 860px, got {at_860}"
        assert at_859["dualCols"] == 1, f"Expected 1-column .accum-dual-grid at 859px, got {at_859}"

        at_721 = _measure_cascade(721)
        at_720 = _measure_cascade(720)
        assert at_721["appMainPadLeft"] == pytest.approx(20.0, abs=0.5), f"Unexpected 721px .app-main: {at_721}"
        assert at_720["appMainPadLeft"] == pytest.approx(12.0, abs=0.5), f"Unexpected 720px .app-main: {at_720}"
        assert at_721["cardPadTop"] > at_720["cardPadTop"] + 2.5, f"Expected widget-card padding step at 720px: {at_721} vs {at_720}"

        # App bar & 6-tab visibility across 1000px, 1150px, and 1440px:
        # `.brand-title` ("Ebenezer Money") must never split mid-word across lines and zero tabs may clip.
        for hdr_w in (1000, 1150, 1440):
            browser.set_viewport(ViewportSpec(hdr_w, 900, 1.0, False))
            hdr_chk = browser.eval_js(
                """(() => {
                    const brand = document.querySelector(".brand-title");
                    let brandLineRects = 0;
                    if (brand && brand.firstChild) {
                        const rng = document.createRange();
                        rng.selectNodeContents(brand);
                        brandLineRects = rng.getClientRects().length;
                    }
                    const tabsEl = document.querySelector(".app-tabs");
                    const tr = tabsEl ? tabsEl.getBoundingClientRect() : null;
                    const winW = window.innerWidth;
                    const clippedTabs = [];
                    document.querySelectorAll(".app-tabs [role=tab]").forEach((t) => {
                        const r = t.getBoundingClientRect();
                        if (
                            r.width <= 0 ||
                            r.left < -1 ||
                            r.right > winW + 1 ||
                            (tr && (r.left < tr.left - 1 || r.right > tr.right + 1))
                        ) {
                            clippedTabs.push({
                                id: t.id,
                                left: Math.round(r.left),
                                right: Math.round(r.right),
                                tabsLeft: tr ? Math.round(tr.left) : null,
                                tabsRight: tr ? Math.round(tr.right) : null,
                            });
                        }
                    });
                    return {
                        brandLineRects,
                        clippedTabs,
                        overflow: document.documentElement.scrollWidth - winW,
                    };
                })()"""
            )
            assert hdr_chk["brandLineRects"] == 1, f"Brand title wrapped across lines at {hdr_w}px: {hdr_chk}"
            assert hdr_chk["clippedTabs"] == [], f"Clipped/hidden menu tabs at {hdr_w}px: {hdr_chk}"
            assert hdr_chk["overflow"] <= 0, f"Horizontal overflow at {hdr_w}px: {hdr_chk}"

        # Verify Year-0 tooltip wrapping & zero truncation on `#decum-cashflows-chart` across 375px & 1000px
        for tip_w in (375, 1000):
            browser.set_viewport(ViewportSpec(tip_w, 900, 1.0, False))
            tip_chk = browser.eval_js(
                """(() => {
                    const host = document.getElementById("decum-cashflows-chart");
                    if (!host || !window.Plotly || !Array.isArray(host.data) || host.data.length === 0) {
                        return { skipped: true };
                    }
                    const origCd0 = host.data[0].customdata ? host.data[0].customdata.slice() : null;
                    if (origCd0 && origCd0.length > 0 && !String(origCd0[0]).includes("taken YTD")) {
                        host.data[0].customdata[0] = "<br>  $31,279 full year<br>  ($5,000 taken YTD ·<br>   $26,279 remaining)";
                        if (host._fullData && host._fullData[0] && Array.isArray(host._fullData[0].customdata)) {
                            host._fullData[0].customdata[0] = host.data[0].customdata[0];
                        }
                    }
                    window.Plotly.Fx.hover(host, [{ curveNumber: 0, pointNumber: 0 }], "xy");
                    const hostRect = host.getBoundingClientRect();
                    const pathEl = host.querySelector("g.hoverlayer g.hovertext path, g.hoverlayer path");
                    const pathRect = pathEl ? pathEl.getBoundingClientRect() : null;
                    const tspans = Array.from(host.querySelectorAll("g.hoverlayer tspan.line, g.hoverlayer text")).map((el) => {
                        const r = el.getBoundingClientRect();
                        return {
                            text: (el.textContent || "").trim(),
                            left: Math.round(r.left),
                            right: Math.round(r.right),
                            width: Math.round(r.width),
                        };
                    }).filter((x) => x.width > 0);
                    if (origCd0) {
                        host.data[0].customdata[0] = origCd0[0];
                        if (host._fullData && host._fullData[0] && Array.isArray(host._fullData[0].customdata)) {
                            host._fullData[0].customdata[0] = origCd0[0];
                        }
                    }
                    return {
                        skipped: false,
                        hostLeft: Math.round(hostRect.left),
                        hostRight: Math.round(hostRect.right),
                        pathLeft: pathRect ? Math.round(pathRect.left) : null,
                        pathRight: pathRect ? Math.round(pathRect.right) : null,
                        tspanCount: tspans.length,
                        maxTextRight: tspans.reduce((m, t) => Math.max(m, t.right), 0),
                    };
                })()"""
            )
            assert tip_chk.get("skipped") is False, f"Expected #decum-cashflows-chart mounted: {tip_chk}"
            assert tip_chk["pathRight"] is not None, f"Expected Plotly unified hover box rendered at {tip_w}px: {tip_chk}"
            assert tip_chk["pathLeft"] >= tip_chk["hostLeft"] - 2, f"Tooltip clipped on left at {tip_w}px: {tip_chk}"
            assert tip_chk["pathRight"] <= tip_chk["hostRight"] + 2, f"Tooltip clipped on right at {tip_w}px: {tip_chk}"
            assert tip_chk["maxTextRight"] <= tip_chk["pathRight"] + 2, f"Tooltip text overflowed hover box at {tip_w}px: {tip_chk}"

        browser.assert_clean("cssom_color_token_hygiene_and_cascade_breakpoints")
    finally:
        browser.close()
        server.stop()


def test_characterization_pair5_dialog_account_selects_matches_snapshot(tmp_path: Path) -> None:
    """Characterization Pair 5 (`--gui` tier): dialog account `<select>` option builders."""
    from tests._characterization_harness import (
        CHARACTERIZATION_DIR,
        evaluate_pair5_dialog_account_selects,
    )
    from tests._golden_harness import format_snapshot_diff
    from tests.e2e._cdp_helper import find_chrome_binary, find_node_binary

    if not find_chrome_binary() or not find_node_binary():
        pytest.skip("Headless Chrome or Node.js unavailable in this environment.")
    target = CHARACTERIZATION_DIR / "pair5_dialog_account_selects.json"
    assert target.is_file(), f"Missing characterization fixture {target}"
    expected = json.loads(target.read_text(encoding="utf-8"))
    actual = evaluate_pair5_dialog_account_selects(work_dir=tmp_path / "p5")
    diffs = format_snapshot_diff(expected, actual)
    assert diffs == [], "Pair 5 characterization drift:\n  " + "\n  ".join(diffs)


def test_headless_chrome_mobile_viewports_zero_overflow(
    tmp_db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Launches the live Ebenezer Money ASGI app and inspects real headless Chromium layout geometry
    at 375x812 and 430x932 across all 7 tabs (including Reports and Guides catalog & reader), all 5 life stages,
    and all 12 modal dialogs.
    """
    chrome_bin = find_chrome_binary()
    node_bin = shutil.which("node")
    if not chrome_bin or not node_bin:
        pytest.skip("Headless Google Chrome or Node.js is not available in this environment.")

    if not guides_loader.list_guides():
        guides_root = tmp_path / "mobile_audit_guides"
        gdir = guides_root / "compounding-mobile-check"
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / "guide.json").write_text(
            json.dumps(
                {
                    "slug": "compounding-mobile-check",
                    "title": "Why Early Compounding Shapes Retirement Wealth",
                    "track_id": "saving_and_compounding",
                    "track_title": "Saving & Compounding",
                    "order": 1,
                    "summary": "I examine 30-year compounding outcomes and drawdown recovery across historical markets.",
                    "reading_minutes": 5,
                    "related_tab": "projections",
                    "body_markdown": (
                        "📌 **Summary & Key Takeaways**\n"
                        "- I evaluate real compounding using g ≈ μ - σ² ÷ 2.\n\n"
                        "{{chart:mobile_cone_1}}\n\n"
                        "| Horizon | Monthly Savings | Ending Value | Real Multiple |\n"
                        "| --- | --- | --- | --- |\n"
                        "| 20 Years | $1,000 | $412,000 | 1.72× |\n"
                        "| 30 Years | $1,000 | $980,000 | 2.72× |\n"
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (gdir / "charts.json").write_text(
            json.dumps(
                {
                    "mobile_cone_1": {
                        "title": "30-Year Real Wealth Path",
                        "subtitle": "Inflation-adjusted portfolio value ($)",
                        "data": [
                            {
                                "type": "scatter",
                                "mode": "lines",
                                "name": "Median Path",
                                "x": [0, 10, 20, 30],
                                "y": [12000, 165000, 412000, 980000],
                            }
                        ],
                        "layout": {
                            "xaxis": {"title": {"text": "Years"}},
                            "yaxis": {"title": {"text": "Value ($)"}, "type": "log"},
                        },
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(guides_loader, "DEFAULT_GUIDES_DIR", guides_root)

    import threading
    from datetime import timedelta
    from ebenezer.config import CALC_MIN_MC_RUNS
    from ebenezer.database import create_account, create_transaction, update_user_profile
    from ebenezer.finance.date_utils import eastern_today

    update_user_profile({"mc_runs": int(CALC_MIN_MC_RUNS)}, db_path=tmp_db_path)

    vp_today_iso = eastern_today().isoformat()
    vp_future_iso = (eastern_today() + timedelta(days=7)).isoformat()
    vp_cc = create_account("Viewport Venture Card", "credit_card", owner="joint", db_path=tmp_db_path)
    create_account("Home Mortgage", "loan", owner="person_1", db_path=tmp_db_path)
    create_transaction(
        account_id=vp_cc["id"],
        posted_date=vp_today_iso,
        tx_type="cash_out",
        payee="Statement Purchases",
        amount=-15000.0,
        category="essential",
        db_path=tmp_db_path,
    )
    create_transaction(
        account_id=1,
        posted_date=vp_future_iso,
        tx_type="transfer",
        payee="Scheduled Venture Payment",
        amount=-14200.0,
        transfer_account_id=vp_cc["id"],
        db_path=tmp_db_path,
    )

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    app_url = f"http://127.0.0.1:{port}/"
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"{app_url}api/state/revision", timeout=0.5):
                break
        except Exception:
            time.sleep(0.15)

    cdp_port = _free_port()
    user_data_dir = tmp_path / "chrome_profile"
    user_data_dir.mkdir(parents=True, exist_ok=True)
    chrome_proc = subprocess.Popen(
        [
            chrome_bin,
            "--headless=new",
            f"--remote-debugging-port={cdp_port}",
            "--remote-allow-origins=*",
            f"--user-data-dir={user_data_dir}",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-gpu",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = None
        for _ in range(50):
            try:
                raw = urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=0.5).read()
                targets = json.loads(raw)
                if targets and targets[0].get("webSocketDebuggerUrl"):
                    ws_url = targets[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.15)
        assert ws_url, "Failed to attach to headless Chrome DevTools WebSocket"

        audit_js = r"""
const ws = new WebSocket(process.argv[2]);
const appUrl = process.argv[3];
const vpTodayIso = process.argv[4];
let seq = 1;
const pending = new Map();
ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) reject(new Error(JSON.stringify(msg.error)));
    else resolve(msg.result);
  }
};
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = seq++;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});

ws.onopen = async () => {
  try {
    await send("Page.enable");
    await send("Runtime.enable");
    await send("Network.enable");
    const pageErrors = [];
    const failedRequests = [];
    ws.addEventListener("message", (ev) => {
      const m = JSON.parse(ev.data);
      if (m.method === "Runtime.exceptionThrown") {
        pageErrors.push(JSON.stringify(m.params));
      } else if (m.method === "Network.responseReceived" && m.params?.response?.status >= 400) {
        failedRequests.push({ url: m.params.response.url, status: m.params.response.status });
      }
    });

    await send("Emulation.setDeviceMetricsOverride", { width: 375, height: 812, deviceScaleFactor: 2, mobile: true });
    await send("Page.navigate", { url: appUrl });

    const runViewportPass = async (vpWidth, vpHeight, isMobile) => {
      await send("Emulation.setDeviceMetricsOverride", {
        width: vpWidth,
        height: vpHeight,
        deviceScaleFactor: isMobile ? 2 : 1,
        mobile: isMobile,
      });
      await new Promise((r) => setTimeout(r, 250));
      const expr = `(async () => {
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        for (let i = 0; i < 60; i++) {
          if (document.readyState === "complete" && document.querySelector("#dashboard-grid article.widget-card")) break;
          await wait(150);
        }
        window.dispatchEvent(new Event("resize"));
        await wait(350);

        const measureCtx = (window.__wcMeasureCanvas || (window.__wcMeasureCanvas = document.createElement("canvas"))).getContext("2d");
        const inspectClippedSelects = (scope, contextLabel) => {
          const clipped = [];
          scope.querySelectorAll("select:not(.sr-only)").forEach((sel) => {
            if (sel.hidden || getComputedStyle(sel).display === "none") return;
            const sr = sel.getBoundingClientRect();
            if (sr.width === 0 || sr.height === 0) return;
            const opt = sel.options[sel.selectedIndex];
            if (!opt || !opt.text) return;
            const cs = getComputedStyle(sel);
            measureCtx.font = cs.font || (cs.fontWeight + " " + cs.fontSize + " " + cs.fontFamily);
            const selectedOptionTextWidth = measureCtx.measureText(opt.text.trim()).width;
            const padL = parseFloat(cs.paddingLeft) || 0;
            const padR = parseFloat(cs.paddingRight) || 0;
            const selectInnerAvailableWidth = sel.clientWidth - padL - padR - 14;
            if (selectedOptionTextWidth > selectInnerAvailableWidth + 2) {
              clipped.push({
                context: contextLabel,
                id: sel.id || sel.name || sel.className,
                selectedText: opt.text.trim(),
                selectedOptionTextWidth: Math.round(selectedOptionTextWidth),
                selectInnerAvailableWidth: Math.round(selectInnerAvailableWidth),
                selectW: Math.round(sr.width),
              });
            }
          });
          return clipped;
        };

        const inspectPage = (label) => {
          const docSw = document.documentElement.scrollWidth;
          const winW = window.innerWidth;
          const offscreenTabs = [];
          const tabsBox = document.querySelector(".app-tabs")?.getBoundingClientRect() || null;
          document.querySelectorAll(".app-tabs [role=tab]").forEach((t) => {
            const r = t.getBoundingClientRect();
            if (
              r.right > winW + 1 ||
              r.left < -1 ||
              (tabsBox && (r.right > tabsBox.right + 1 || r.left < tabsBox.left - 1))
            ) {
              offscreenTabs.push({ id: t.id, left: Math.round(r.left), right: Math.round(r.right) });
            }
          });
          const clippedPlotly = [];
          document.querySelectorAll(".plotly-chart-host, .plotly-sankey-host").forEach((host) => {
            const hr = host.getBoundingClientRect();
            if (hr.width === 0) return;
            host.querySelectorAll("svg.main-svg g.annotation").forEach((g) => {
              const gr = g.getBoundingClientRect();
              if (gr.width > 0 && (gr.right > hr.right + 2 || gr.left < hr.left - 2)) {
                clippedPlotly.push({
                  hostId: host.id,
                  text: (g.textContent || "").slice(0, 50),
                  right: Math.round(gr.right),
                  hostRight: Math.round(hr.right),
                });
              }
            });
          });
          const hiddenViolations = [];
          document.querySelectorAll("[hidden]").forEach((el) => {
            if (getComputedStyle(el).display !== "none") {
              hiddenViolations.push(el.id || el.className || el.tagName);
            }
          });
          const titleViolations = [];
          document.querySelectorAll("[title]").forEach((el) => {
            if (!(el instanceof SVGElement)) {
              titleViolations.push(el.id || el.tagName);
            }
          });
          const clippedSelects = inspectClippedSelects(document, label);
          return { label, docSw, winW, overflow: docSw - winW, offscreenTabs, clippedPlotly, hiddenViolations, titleViolations, clippedSelects };
        };

        const waitIdle = async () => {
          for (let i = 0; i < 600; i++) {
            const busy = document.getElementById("global-busy-banner");
            const tabs = document.querySelector(".app-tabs");
            const projReady =
              window.WC?.state?.activeTab !== "projections" ||
              !Boolean(window.WC?.state?.payload?.projections_deferred);
            if ((!busy || busy.hidden) && (!tabs || !tabs.inert) && projReady) break;
            await wait(150);
          }
          await wait(120);
        };

        const popoverChecks = [];
        const checkPopoverButton = async (btnSelector, expectedTargetId) => {
          const btn = document.querySelector(btnSelector);
          const target = document.getElementById(expectedTargetId);
          if (!btn || !target) {
            popoverChecks.push({ id: expectedTargetId, found: false });
            return;
          }
          const attrVal = target.getAttribute("popover");
          btn.click();
          await wait(50);
          const opened = target.matches(":popover-open");
          const r = target.getBoundingClientRect();
          const sw = target.scrollWidth;
          const cw = target.clientWidth;
          if (typeof target.hidePopover === "function" && opened) {
            target.hidePopover();
            await wait(30);
          }
          const closed = !target.matches(":popover-open");
          popoverChecks.push({
            id: expectedTargetId,
            found: true,
            attrVal,
            opened,
            closed,
            sw,
            cw,
            left: Math.round(r.left),
            right: Math.round(r.right),
            winW: window.innerWidth,
          });
        };

        let mobileHeaderCheck = null;
        if (${vpWidth} <= 720) {
          const appBarEl = document.querySelector(".app-bar");
          const menuBtn = document.getElementById("btn-mobile-menu");
          const drawerEl = document.getElementById("app-mobile-nav-panel");
          const closeBtn = document.getElementById("btn-close-mobile-menu");
          const appBarHeightClosed = appBarEl ? Math.round(appBarEl.getBoundingClientRect().height) : 0;
          const menuBtnRect = menuBtn ? menuBtn.getBoundingClientRect() : null;
          menuBtn?.click();
          await wait(60);
          const drawerOpened = Boolean(drawerEl && drawerEl.matches(":popover-open"));
          const drawerTabs = Array.from(document.querySelectorAll("#app-mobile-nav-panel .app-tabs [role=tab]"));
          const drawerTabsVisible = drawerTabs.filter((t) => {
            const tr = t.getBoundingClientRect();
            return tr.width > 0 && tr.height >= 43.5 && tr.left >= 0 && tr.right <= window.innerWidth + 1;
          }).length;
          await checkPopoverButton("#btn-app-freshness", "app-freshness-popover");
          closeBtn?.click();
          await wait(50);
          const drawerClosed = Boolean(drawerEl && !drawerEl.matches(":popover-open"));
          mobileHeaderCheck = {
            appBarHeightClosed,
            menuBtnHeight: menuBtnRect ? Math.round(menuBtnRect.height) : 0,
            drawerOpened,
            drawerTabsVisible,
            drawerClosed,
          };
        } else {
          await checkPopoverButton("#btn-app-freshness", "app-freshness-popover");
        }

        const results = [];
        let registerIsoDates = { count: 0, wrapped: [], nonNowrap: [] };
        let guardrailsCheck = null;
        let guideStickyCheck = null;
        let ssSweepTableCheck = null;
        for (const tab of ["overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"]) {
          await waitIdle();
          document.querySelector('[data-app-tab="' + tab + '"]').click();
          await wait(300);
          await waitIdle();
          document.querySelectorAll("details").forEach((d) => { d.open = true; });
          await wait(100);
          results.push(inspectPage("tab:" + tab + "@" + ${vpWidth}));
          if (tab === "overview") {
            await checkPopoverButton("#btn-overview-run-rate-info", "overview-run-rate-popover");
            if (document.querySelector('[popovertarget="overview-debt-popover"]')) {
              await checkPopoverButton('[popovertarget="overview-debt-popover"]', "overview-debt-popover");
            }
            if (document.getElementById("btn-overview-upcoming-info")) {
              await checkPopoverButton("#btn-overview-upcoming-info", "overview-upcoming-popover");
            }
          } else if (tab === "accounts") {
            const dateCells = Array.from(document.querySelectorAll("#register-tx-tbody .register-date-cell"));
            const wrapped = [];
            const nonNowrap = [];
            dateCells.forEach((cell) => {
              if (getComputedStyle(cell).whiteSpace !== "nowrap") {
                nonNowrap.push(cell.textContent.trim());
              }
              const range = document.createRange();
              range.selectNodeContents(cell);
              const rects = range.getClientRects();
              if (rects.length !== 1) {
                wrapped.push({ text: cell.textContent.trim(), rectCount: rects.length });
              }
            });
            registerIsoDates = { count: dateCells.length, wrapped, nonNowrap };
            // T2-04: Verify #app-bar-datafile-select (with Demo household label), #register-account-filter
            // (with Home Mortgage label), and #csv-mapper-account (Multi-account option) never clip on 375 & 768
            if (${vpWidth} === 375 || ${vpWidth} === 768) {
              const dfSel = document.getElementById("app-bar-datafile-select");
              const regAcctSel = document.getElementById("register-account-filter");
              const wasDfHidden = dfSel ? dfSel.hidden : true;
              const prevDfHtml = dfSel ? dfSel.innerHTML : "";
              const prevRegVal = regAcctSel ? regAcctSel.value : "";
              if (dfSel) {
                dfSel.innerHTML = '<option value="demo" selected>Demo: Medicare &amp; Spousal SS</option>';
                dfSel.hidden = false;
              }
              if (regAcctSel && regAcctSel.options.length > 0) {
                const mortgageOpt = Array.from(regAcctSel.options).find((o) =>
                  (o.textContent || "").includes("Home Mortgage")
                );
                if (mortgageOpt) regAcctSel.value = mortgageOpt.value;
              }
              const drawerForT204 = ${vpWidth} <= 720 ? document.getElementById("app-mobile-nav-panel") : null;
              if (drawerForT204 && typeof drawerForT204.showPopover === "function" && !drawerForT204.matches(":popover-open")) {
                drawerForT204.showPopover();
                await wait(40);
              }
              results.push(inspectPage("tab:accounts:t2-04-selects@" + ${vpWidth}));
              if (drawerForT204 && drawerForT204.matches(":popover-open")) {
                drawerForT204.hidePopover();
                await wait(30);
              }
              if (dfSel) {
                dfSel.innerHTML = prevDfHtml;
                dfSel.hidden = wasDfHidden;
              }
              if (regAcctSel) {
                regAcctSel.value = prevRegVal;
              }
              if (typeof window.WC?.modals?.openEbenezerCsvMapper === "function") {
                await window.WC.modals.openEbenezerCsvMapper({
                  accountId: 0,
                  filename: "pasted_transactions.csv",
                  initialMode: "paste",
                });
                results.push(inspectPage("dialog:csv-mapper-multi@" + ${vpWidth}));
                document.getElementById("csv-mapper-dialog")?.close();
              }
            }
            const endInp = document.getElementById("register-end-date");
            if (endInp) {
              endInp.value = "${vpTodayIso}";
              endInp.dispatchEvent(new Event("change", { bubbles: true }));
              await wait(150);
              await waitIdle();
              results.push(inspectPage("tab:accounts:hidden-future-bar@" + ${vpWidth}));
              document.getElementById("btn-clear-register-end-date")?.click();
              await wait(120);
              await waitIdle();
            }
            const osDlgForPop = document.getElementById("opening-setup-dialog");
            if (osDlgForPop && typeof osDlgForPop.showModal === "function") {
              osDlgForPop.showModal();
              await wait(40);
              await checkPopoverButton("#btn-opening-setup-info", "opening-setup-popover");
              osDlgForPop.close();
            }
            const recDlgForPop = document.getElementById("reconcile-dialog");
            const recInvForPop = document.getElementById("reconcile-investment-section");
            if (recDlgForPop && typeof recDlgForPop.showModal === "function") {
              if (recInvForPop) recInvForPop.hidden = false;
              recDlgForPop.showModal();
              await wait(40);
              await checkPopoverButton("#btn-reconcile-shares-info", "reconcile-shares-popover");
              recDlgForPop.close();
            }
          } else if (tab === "portfolios") {
            if (document.getElementById("btn-portfolio-groups-info")) {
              await checkPopoverButton("#btn-portfolio-groups-info", "portfolio-groups-popover");
            }
            await checkPopoverButton('[popovertarget="portfolio-execution-popover"]', "portfolio-execution-popover");
            if (document.querySelector('[popovertarget="trade-highlights-popover"]')) {
              await checkPopoverButton('[popovertarget="trade-highlights-popover"]', "trade-highlights-popover");
            }
          } else if (tab === "projections") {
            await checkPopoverButton("#btn-lifecycle-stage-info", "lifecycle-stage-popover");
            if (document.getElementById("btn-fi-spending-info")) {
              await checkPopoverButton("#btn-fi-spending-info", "fi-spending-breakdown-popover");
            }
            if (document.getElementById("btn-fi-gap-spending-info")) {
              await checkPopoverButton("#btn-fi-gap-spending-info", "fi-gap-spending-popover");
            }
            await checkPopoverButton("#btn-scorecard-spending-info", "scorecard-spending-popover");
            await checkPopoverButton("#btn-proj-retirement-basis-info", "proj-retirement-portfolio-popover");
            await checkPopoverButton("#btn-proj-optimization-goal-info", "proj-optimization-goal-popover");
            await checkPopoverButton('[popovertarget="proj-return-basis-popover"]', "proj-return-basis-popover");
            if (document.getElementById("btn-ss-claiming-sweep-info")) {
              await checkPopoverButton("#btn-ss-claiming-sweep-info", "ss-claiming-sweep-popover");
            }
            const ssWrapEl = document.querySelector(".ss-sweep-table-wrapper");
            if (ssWrapEl) {
              ssSweepTableCheck = {
                rowCount: ssWrapEl.querySelectorAll("tbody tr").length,
                scrollHeight: ssWrapEl.scrollHeight,
                clientHeight: ssWrapEl.clientHeight,
              };
            }
            if (document.getElementById("btn-decum-cashflows-info")) {
              await checkPopoverButton("#btn-decum-cashflows-info", "decum-cashflows-popover");
            }
            const wiToggleBtn = document.getElementById("btn-toggle-what-if-drawer");
            if (wiToggleBtn) {
              wiToggleBtn.click();
              await wait(60);
              results.push(inspectPage("tab:projections:what-if@" + ${vpWidth}));
              wiToggleBtn.click();
              await wait(40);
            }
          } else if (tab === "settings") {
            if (
              document.getElementById("btn-retirement-planning-mode-info") &&
              !document.getElementById("prof-retirement-planning-mode-wrap")?.hidden
            ) {
              await checkPopoverButton("#btn-retirement-planning-mode-info", "retirement-planning-mode-popover");
            }
            await checkPopoverButton("#btn-dollars-mode-info", "dollars-mode-popover");
            await checkPopoverButton("#btn-bond-cash-info", "bond-cash-assumptions-popover");
            await checkPopoverButton("#btn-tax-estate-info", "tax-estate-popover");
            await checkPopoverButton("#btn-optimization-goal-info", "optimization-goal-settings-popover");
            await checkPopoverButton("#btn-trend-params-info", "trend-params-popover");
            const stageOverrideSel = document.getElementById("prof-stage-override");
            if (stageOverrideSel) {
              const prevStageVal = stageOverrideSel.value;
              stageOverrideSel.value = "4";
              results.push(inspectPage("tab:settings:stage-override-wide@" + ${vpWidth}));
              stageOverrideSel.value = prevStageVal;
            }
            const spendingSel = document.getElementById("prof-spending-policy");
            const guardrailsWrap = document.getElementById("prof-guardrails-fields-wrap");
            if (spendingSel && guardrailsWrap) {
              const prevPolicy = spendingSel.value;
              spendingSel.value = "dynamic";
              spendingSel.dispatchEvent(new Event("input", { bubbles: true }));
              await wait(60);
              results.push(inspectPage("tab:settings:guardrails@" + ${vpWidth}));
              const wrapRect = guardrailsWrap.getBoundingClientRect();
              const inputIds = [
                "prof-swr-adjustment",
                "prof-change-cap-upper",
                "prof-change-cap-lower",
                "prof-withdrawal-floor",
              ];
              const inputs = inputIds.map((id) => {
                const el = document.getElementById(id);
                const r = el ? el.getBoundingClientRect() : null;
                return {
                  id,
                  width: r ? Math.round(r.width) : 0,
                  height: r ? Math.round(r.height) : 0,
                  left: r ? Math.round(r.left) : -1,
                  right: r ? Math.round(r.right) : 99999,
                };
              });
              guardrailsCheck = {
                prevPolicy,
                wrapHiddenAfterDynamic: Boolean(guardrailsWrap.hidden),
                wrapDisplay: getComputedStyle(guardrailsWrap).display,
                sw: guardrailsWrap.scrollWidth,
                cw: guardrailsWrap.clientWidth,
                left: Math.round(wrapRect.left),
                right: Math.round(wrapRect.right),
                winW: window.innerWidth,
                inputs,
                restoredHidden: false,
                restoredDisabled: false,
              };
              spendingSel.value = prevPolicy;
              spendingSel.dispatchEvent(new Event("change", { bubbles: true }));
              await wait(60);
              guardrailsCheck.restoredHidden = Boolean(guardrailsWrap.hidden);
              guardrailsCheck.restoredDisabled = Boolean(
                document.getElementById("prof-swr-adjustment")?.disabled
              );
            }
          }
          if (tab === "guides") {
            for (let g = 0; g < 100 && !document.querySelector("[data-open-guide]"); g++) {
              await wait(100);
            }
            const openGuideBtn = document.querySelector("[data-open-guide]");
            if (openGuideBtn) {
              openGuideBtn.click();
              await wait(250);
              await waitIdle();
              results.push(inspectPage("tab:guides:reader@" + ${vpWidth}));
              window.scrollTo(0, 900);
              await wait(120);
              const appBarEl = document.querySelector(".app-bar");
              const tbEl = document.querySelector("#guides-panel .guide-reader-toolbar");
              const backEl = document.getElementById("btn-back-to-guides");
              const appBarRect = appBarEl ? appBarEl.getBoundingClientRect() : null;
              const tbRect = tbEl ? tbEl.getBoundingClientRect() : null;
              const backRect = backEl ? backEl.getBoundingClientRect() : null;
              const hitEl = backRect
                ? document.elementFromPoint(
                    Math.round(backRect.left + backRect.width / 2),
                    Math.round(backRect.top + backRect.height / 2)
                  )
                : null;
              const hashWhileReading = window.location.hash;
              window.scrollTo(0, 0);
              window.history.back();
              await wait(200);
              await waitIdle();
              const hashAfterBack = window.location.hash;
              const catalogAfterBack = Boolean(document.getElementById("guides-search-input"));
              document.querySelector("[data-open-guide]")?.click();
              await wait(150);
              await waitIdle();
              document.getElementById("app-tab-guides")?.click();
              await wait(150);
              await waitIdle();
              guideStickyCheck = {
                hashWhileReading,
                appBarBottom: appBarRect ? Math.round(appBarRect.bottom) : null,
                tbTop: tbRect ? Math.round(tbRect.top) : null,
                tbBottom: tbRect ? Math.round(tbRect.bottom) : null,
                tbHeight: tbRect ? Math.round(tbRect.height) : null,
                tbLeft: tbRect ? Math.round(tbRect.left) : null,
                tbRight: tbRect ? Math.round(tbRect.right) : null,
                winW: window.innerWidth,
                winH: window.innerHeight,
                backBtnClickable: Boolean(hitEl && backEl && (hitEl === backEl || backEl.contains(hitEl))),
                hashAfterBack,
                catalogAfterBack,
                hashAfterTabClick: window.location.hash,
                catalogAfterTabClick: Boolean(document.getElementById("guides-search-input")),
              };
            }
          }
        }

        // Check all 5 life stages on Projections (and 2-panel Accumulation layout on Stages 1 & 2)
        await waitIdle();
        document.querySelector('[data-app-tab="projections"]').click();
        await wait(250);
        const accumDualChecks = [];
        const panelTitleLegendOverlaps = [];
        if (!window.__wcAuditStagePayloads) {
          window.__wcAuditStagePayloads = {};
        }
        for (const st of [1, 2, 3, 4, 5]) {
          await waitIdle();
          if (!window.__wcAuditStagePayloads[st]) {
            await window.WC.api.request("/api/profile", {
              method: "PATCH",
              body: JSON.stringify({ stage_override: st }),
            });
            await window.WC.api.refreshDashboard({ resetDirtyForms: true });
            window.__wcAuditStagePayloads[st] = JSON.stringify(window.WC.state.payload);
          } else {
            const origFetch = window.fetch;
            window.fetch = async (url, opts) => {
              if (String(url).includes("/api/dashboard")) {
                return new Response(window.__wcAuditStagePayloads[st], {
                  status: 200,
                  headers: { "Content-Type": "application/json" },
                });
              }
              return origFetch(url, opts);
            };
            try {
              await window.WC.api.refreshDashboard({ resetDirtyForms: true });
            } finally {
              window.fetch = origFetch;
            }
          }
          await wait(150);
          await waitIdle();
          results.push(inspectPage("stage:" + st + "@" + ${vpWidth}));
          if (st === 3 && !popoverChecks.some((p) => p.id === "decum-cashflows-popover")) {
            await checkPopoverButton("#btn-decum-cashflows-info", "decum-cashflows-popover");
          }
          if (st === 1) {
            const pairs = [
              ["accum-cone-title", "accum-wealth-cone-chart"],
              ["accum-hist-title", "accum-fi-hist-chart"],
              ["decum-cone-title", "decum-cone-chart"],
              ["decum-spending-title", "decum-spending-chart"],
              ["decum-buckets-title", "decum-buckets-chart"],
              ["decum-cashflows-title", "decum-cashflows-chart"],
            ];
            for (const [tId, cId] of pairs) {
              const tEl = document.getElementById(tId);
              const cEl = document.getElementById(cId);
              const legEl = cEl ? cEl.querySelector(".legend") : null;
              if (tEl && legEl) {
                const tr = tEl.getBoundingClientRect();
                const lr = legEl.getBoundingClientRect();
                if (tr.bottom > lr.top + 2) {
                  panelTitleLegendOverlaps.push({ tId, cId, titleBottom: Math.round(tr.bottom), legendTop: Math.round(lr.top) });
                }
              }
            }
          }
          if (st === 1 || st === 2) {
            const coneHost = document.getElementById("accum-wealth-cone-chart");
            const histHost = document.getElementById("accum-fi-hist-chart");
            if (coneHost && histHost) {
              const cr = coneHost.getBoundingClientRect();
              const hr = histHost.getBoundingClientRect();
              accumDualChecks.push({
                stage: st,
                coneTop: Math.round(cr.top),
                coneBottom: Math.round(cr.bottom),
                coneRight: Math.round(cr.right),
                histTop: Math.round(hr.top),
                histLeft: Math.round(hr.left),
              });
            }
          }
        }
        if (!window.__wcAuditStagePayloads[0]) {
          await window.WC.api.request("/api/profile", {
            method: "PATCH",
            body: JSON.stringify({ stage_override: 0 }),
          });
          await window.WC.api.refreshDashboard({ resetDirtyForms: true });
          window.__wcAuditStagePayloads[0] = JSON.stringify(window.WC.state.payload);
        } else {
          const origFetch0 = window.fetch;
          window.fetch = async (url, opts) => {
            if (String(url).includes("/api/dashboard")) {
              return new Response(window.__wcAuditStagePayloads[0], {
                status: 200,
                headers: { "Content-Type": "application/json" },
              });
            }
            return origFetch0(url, opts);
          };
          try {
            await window.WC.api.refreshDashboard({ resetDirtyForms: true });
          } finally {
            window.fetch = origFetch0;
          }
        }
        await wait(120);

        // Also inspect Legal / Info panel (#about) for mobile geometry
        await window.WC.nav.openLegalPage("about");
        await wait(120);
        results.push(inspectPage("legal:about@" + ${vpWidth}));
        await window.WC.nav.closeLegalPage();
        await wait(120);

        // Verify tap-target ergonomics on Settings & Portfolios
        await waitIdle();
        document.querySelector('[data-app-tab="settings"]').click();
        await wait(250);
        const settingsVisible = !document.getElementById("settings-extras")?.hidden;
        const dailyTimeWrap = document.getElementById("daily-update-time-wrap");
        const wasDailyHidden = dailyTimeWrap ? dailyTimeWrap.hidden : false;
        if (dailyTimeWrap) dailyTimeWrap.hidden = false;
        const timeInputRect = document.getElementById("daily-update-time-input")?.getBoundingClientRect();
        if (dailyTimeWrap) dailyTimeWrap.hidden = wasDailyHidden;
        const saveProfileRect = document.getElementById("btn-add-category-rule")?.getBoundingClientRect();

        document.querySelector('[data-app-tab="portfolios"]').click();
        await wait(250);
        const stratAcc = document.getElementById("portfolio-strategy-accordion");
        if (stratAcc) stratAcc.open = true;
        await wait(60);
        const sleeveSelRect = document.querySelector(".sleeve-select")?.getBoundingClientRect();

        // Check all 12 dialogs with dynamic content expanded
        document.querySelector('[data-app-tab="overview"]').click();
        await wait(200);
        const dialogChecks = [];
        const txTransfer = document.getElementById("tx-transfer-fields");
        const txSec = document.getElementById("tx-security-fields");
        const txBasis = document.getElementById("tx-basis-field-wrap");
        const txDelBtn = document.getElementById("btn-delete-tx-from-dialog");
        const txSplitChk = document.getElementById("tx-is-split-toggle");
        if (txSplitChk) {
          txSplitChk.checked = true;
          txSplitChk.dispatchEvent(new Event("change", { bubbles: true }));
        }
        if (txTransfer) txTransfer.hidden = false;
        if (txSec) txSec.hidden = false;
        if (txBasis) txBasis.hidden = false;
        if (txDelBtn) txDelBtn.hidden = false;
        const acctPortWrap = document.getElementById("acct-add-portfolio-wrap");
        const acctDelBtn = document.getElementById("btn-delete-account-from-dialog");
        if (acctPortWrap) acctPortWrap.hidden = false;
        if (acctDelBtn) acctDelBtn.hidden = false;
        const capexDelBtn = document.getElementById("btn-delete-capex-from-dialog");
        if (capexDelBtn) capexDelBtn.hidden = false;
        const csvCols = document.getElementById("csv-mapper-columns-section");
        const csvPrev = document.getElementById("csv-mapper-preview-wrapper");
        if (csvCols) csvCols.hidden = false;
        if (csvPrev) csvPrev.hidden = false;
        const openPosBlock = document.getElementById("opening-setup-positions-block");
        if (openPosBlock) openPosBlock.hidden = false;
        const recInvSec = document.getElementById("reconcile-investment-section");
        const recOpenAcc = document.getElementById("reconcile-opening-check-accordion");
        const recShAcc = document.getElementById("reconcile-shares-accordion");
        if (recInvSec) recInvSec.hidden = false;
        if (recOpenAcc) recOpenAcc.open = true;
        if (recShAcc) recShAcc.open = true;

        document.getElementById("btn-sankey-manage-categories")?.click();
        await wait(80);
        const catDlg = document.getElementById("category-rules-dialog");
        if (catDlg && catDlg.open) {
          const r = catDlg.getBoundingClientRect();
          dialogChecks.push({
            id: "category-rules-dialog",
            sw: catDlg.scrollWidth,
            cw: catDlg.clientWidth,
            left: Math.round(r.left),
            right: Math.round(r.right),
            winW: window.innerWidth,
          });
          catDlg.close();
        }

        await window.WC.ui.openSamplePickerDialog();
        await wait(60);
        const spDlg = document.getElementById("sample-picker-dialog");
        if (spDlg && spDlg.open) {
          const r = spDlg.getBoundingClientRect();
          const closeIcon = spDlg.querySelector(".dialog-close-icon");
          const closeRect = closeIcon ? closeIcon.getBoundingClientRect() : null;
          dialogChecks.push({
            id: "sample-picker-dialog",
            sw: spDlg.scrollWidth,
            cw: spDlg.clientWidth,
            left: Math.round(r.left),
            right: Math.round(r.right),
            winW: window.innerWidth,
            closeW: closeRect ? Math.round(closeRect.width) : null,
            closeH: closeRect ? Math.round(closeRect.height) : null,
            cardCount: spDlg.querySelectorAll(".sample-picker-card").length,
          });
          spDlg.close();
        }

        if (window.WC?.ui?.openWelcomeWizard) {
          let maxWizSw = 0;
          let minWizCw = 99999;
          let wizRect = null;
          for (const stepIdx of [1, 2, 3, 4]) {
            window.WC.ui.openWelcomeWizard(stepIdx);
            await wait(40);
            const wDlg = document.getElementById("welcome-wizard-dialog");
            if (wDlg && wDlg.open) {
              maxWizSw = Math.max(maxWizSw, wDlg.scrollWidth);
              minWizCw = Math.min(minWizCw, wDlg.clientWidth);
              wizRect = wDlg.getBoundingClientRect();
            }
          }
          const wDlgFinal = document.getElementById("welcome-wizard-dialog");
          if (wDlgFinal && wizRect) {
            dialogChecks.push({
              id: "welcome-wizard-dialog",
              sw: maxWizSw,
              cw: minWizCw,
              left: Math.round(wizRect.left),
              right: Math.round(wizRect.right),
              winW: window.innerWidth,
              closeW: null,
              closeH: null,
            });
            wDlgFinal.close();
          }
        }

        const otherDialogs = [
          "transaction-add-dialog",
          "category-delete-dialog",
          "save-strategy-dialog",
          "portfolio-manage-dialog",
          "capex-edit-dialog",
          "archive-preview-dialog",
          "csv-mapper-dialog",
          "opening-setup-dialog",
          "reconcile-dialog",
          "account-add-dialog",
          "import-dialog",
          "simplefin-dialog",
          "datafile-manage-dialog",
          "program-migration-dialog",
          "category-consolidate-dialog",
          "confirm-delete-dialog",
        ];
        for (const dId of otherDialogs) {
          const dlg = document.getElementById(dId);
          if (dlg && typeof dlg.showModal === "function") {
            dlg.showModal();
            await wait(40);
            const r = dlg.getBoundingClientRect();
            const closeIcon = dlg.querySelector(".dialog-close-icon");
            const closeRect = closeIcon ? closeIcon.getBoundingClientRect() : null;
            const dlgClippedSelects = inspectClippedSelects(dlg, "dialog:" + dId + "@" + ${vpWidth});
            if (dId === "account-add-dialog") {
              const inhSec = document.getElementById("acct-inherited-section");
              const inhWrap = document.getElementById("acct-inherited-fields-wrap");
              const prevInhSec = inhSec ? inhSec.hidden : true;
              const prevInhWrap = inhWrap ? inhWrap.hidden : true;
              if (inhSec) inhSec.hidden = false;
              if (inhWrap) inhWrap.hidden = false;
              dlgClippedSelects.push(...inspectClippedSelects(dlg, "dialog:account-add-inherited@" + ${vpWidth}));
              if (inhSec) inhSec.hidden = prevInhSec;
              if (inhWrap) inhWrap.hidden = prevInhWrap;
            }
            if (dId === "capex-edit-dialog") {
              const fsSel = document.getElementById("capex-edit-funding-source");
              const originSel = document.getElementById("capex-edit-origin");
              const faWrap = document.getElementById("capex-edit-funding-account-wrap");
              const prevFaHidden = faWrap ? faWrap.hidden : false;
              if (faWrap) faWrap.hidden = false;
              if (originSel) {
                const prevOrigin = originSel.value;
                originSel.value = "pre_existing_asset";
                dlgClippedSelects.push(...inspectClippedSelects(dlg, "dialog:capex-edit-origin-wide@" + ${vpWidth}));
                originSel.value = prevOrigin;
              }
              if (fsSel) {
                const prevFs = fsSel.value;
                fsSel.value = "qcd";
                dlgClippedSelects.push(...inspectClippedSelects(dlg, "dialog:capex-edit-qcd@" + ${vpWidth}));
                fsSel.value = prevFs;
              }
              if (faWrap) faWrap.hidden = prevFaHidden;
            }
            dialogChecks.push({
              id: dId,
              sw: dlg.scrollWidth,
              cw: dlg.clientWidth,
              left: Math.round(r.left),
              right: Math.round(r.right),
              winW: window.innerWidth,
              closeW: closeRect ? Math.round(closeRect.width) : null,
              closeH: closeRect ? Math.round(closeRect.height) : null,
              clippedSelects: dlgClippedSelects,
            });
            dlg.close();
          }
        }

        let portfolioManageEditCheck = null;
        if (window.WC?.ui?.openAppDialog) {
          window.WC.ui.openAppDialog("portfolio-manage-dialog", {
            mode: "rename",
            portfolio_id: "primary",
            expected_version: "1",
            name: "Primary Portfolio",
          });
          await wait(40);
          const pmDlg = document.getElementById("portfolio-manage-dialog");
          const pmRect = pmDlg.getBoundingClientRect();
          portfolioManageEditCheck = {
            sw: pmDlg.scrollWidth,
            cw: pmDlg.clientWidth,
            left: Math.round(pmRect.left),
            right: Math.round(pmRect.right),
            winW: window.innerWidth,
            accountCheckboxCount: pmDlg.querySelectorAll("input[data-portfolio-account-id]").length,
            checkedDisabledCount: pmDlg.querySelectorAll("input[data-portfolio-account-id]:checked:disabled").length,
          };
          pmDlg.close();
        }

        return {
          results,
          dialogChecks,
          portfolioManageEditCheck,
          popoverChecks,
          accumDualChecks,
          panelTitleLegendOverlaps,
          registerIsoDates,
          guardrailsCheck,
          guideStickyCheck,
          ssSweepTableCheck,
          mobileHeaderCheck,
          settingsVisible,
          timeInputH: timeInputRect ? Math.round(timeInputRect.height) : 0,
          saveProfileH: saveProfileRect ? Math.round(saveProfileRect.height) : 0,
          sleeveSelW: sleeveSelRect ? Math.round(sleeveSelRect.width) : null,
        };
      })()`;
      const res = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
      if (res.exceptionDetails) {
        throw new Error("Chrome JS exception: " + JSON.stringify(res.exceptionDetails));
      }
      return res.result.value;
    };

    const vp375 = await runViewportPass(375, 812, true);
    const vp430 = await runViewportPass(430, 932, true);
    const vp768 = await runViewportPass(768, 1024, false);
    const vp1440 = await runViewportPass(1440, 960, false);

    // MF-46: Verify pressing Escape while a [popover="auto"] is open inside a modal <dialog>
    // closes ONLY the popover while keeping dialog.open === true, and a subsequent Escape closes the dialog.
    const escPrep = await send("Runtime.evaluate", {
      expression: `(async () => {
        const dlg = document.getElementById("opening-setup-dialog");
        const btn = document.getElementById("btn-opening-setup-info");
        const pop = document.getElementById("opening-setup-popover");
        if (!dlg || !btn || !pop) return { ready: false };
        if (!dlg.open) dlg.showModal();
        await new Promise((r) => setTimeout(r, 40));
        btn.click();
        await new Promise((r) => setTimeout(r, 40));
        return {
          ready: true,
          dialogOpenBefore: Boolean(dlg.open),
          popoverOpenBefore: pop.matches(":popover-open"),
        };
      })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    await send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Escape",
      code: "Escape",
      windowsVirtualKeyCode: 27,
      nativeVirtualKeyCode: 27,
    });
    await send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Escape",
      code: "Escape",
      windowsVirtualKeyCode: 27,
      nativeVirtualKeyCode: 27,
    });
    await new Promise((r) => setTimeout(r, 160));
    const escAfterFirst = await send("Runtime.evaluate", {
      expression: `(() => {
        const dlg = document.getElementById("opening-setup-dialog");
        const pop = document.getElementById("opening-setup-popover");
        return {
          dialogOpenAfterFirstEscape: Boolean(dlg && dlg.open),
          popoverOpenAfterFirstEscape: Boolean(pop && pop.matches(":popover-open")),
        };
      })()`,
      returnByValue: true,
    });
    await send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key: "Escape",
      code: "Escape",
      windowsVirtualKeyCode: 27,
      nativeVirtualKeyCode: 27,
    });
    await send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "Escape",
      code: "Escape",
      windowsVirtualKeyCode: 27,
      nativeVirtualKeyCode: 27,
    });
    await new Promise((r) => setTimeout(r, 80));
    const escAfterSecond = await send("Runtime.evaluate", {
      expression: `(() => {
        const dlg = document.getElementById("opening-setup-dialog");
        const openAfterSecond = Boolean(dlg && dlg.open);
        if (dlg && dlg.open) dlg.close();
        return { dialogOpenAfterSecondEscape: openAfterSecond };
      })()`,
      returnByValue: true,
    });
    const escapePopoverInDialogCheck = {
      ...(escPrep.result?.value || {}),
      ...(escAfterFirst.result?.value || {}),
      ...(escAfterSecond.result?.value || {}),
    };

    process.stdout.write(
      JSON.stringify({ vp375, vp430, vp768, vp1440, escapePopoverInDialogCheck, pageErrors, failedRequests })
    );
    ws.close();
  } catch (err) {
    console.error(err);
    process.exit(1);
  }
};
"""
        runner_js = tmp_path / "chrome_mobile_audit.mjs"
        runner_js.write_text(audit_js, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(runner_js), ws_url, app_url, vp_today_iso],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert proc.returncode == 0, f"Chrome audit failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        payload = json.loads(proc.stdout)

        assert payload["pageErrors"] == [], f"Unexpected browser JS errors: {payload['pageErrors']}"
        assert payload["failedRequests"] == [], f"Unexpected HTTP >=400 requests: {payload['failedRequests']}"
        esc_check = payload.get("escapePopoverInDialogCheck")
        assert esc_check == {
            "ready": True,
            "dialogOpenBefore": True,
            "popoverOpenBefore": True,
            "dialogOpenAfterFirstEscape": True,
            "popoverOpenAfterFirstEscape": False,
            "dialogOpenAfterSecondEscape": False,
        }, f"Escape inside nested popover-in-dialog failed (MF-46): {esc_check}"

        for vp_key in ("vp375", "vp430", "vp768", "vp1440"):
            vp = payload[vp_key]
            for page_rec in vp["results"]:
                assert page_rec["overflow"] <= 0, f"Horizontal page overflow on {page_rec['label']}: {page_rec}"
                assert page_rec["offscreenTabs"] == [], f"Offscreen clipped tabs on {page_rec['label']}: {page_rec['offscreenTabs']}"
                assert page_rec["clippedPlotly"] == [], f"Clipped Plotly annotations on {page_rec['label']}: {page_rec['clippedPlotly']}"
                assert page_rec["hiddenViolations"] == [], f"Visible [hidden] elements on {page_rec['label']}: {page_rec['hiddenViolations']}"
                assert page_rec["titleViolations"] == [], f"Non-SVG [title] elements on {page_rec['label']}: {page_rec['titleViolations']}"
                assert page_rec["clippedSelects"] == [], f"Clipped <select> option text on {page_rec['label']}: {page_rec['clippedSelects']}"

            assert len(vp["dialogChecks"]) == 19, f"Expected all 19 dialogs checked ({vp_key}), got {[d['id'] for d in vp['dialogChecks']]}"
            gsc = vp.get("guideStickyCheck")
            assert gsc is not None, f"Missing guideStickyCheck ({vp_key})"
            assert str(gsc["hashWhileReading"]).startswith("#guides/"), f"Expected #guides/<slug> hash ({vp_key}): {gsc}"
            assert gsc["tbTop"] is not None and gsc["appBarBottom"] is not None
            assert gsc["appBarBottom"] - 2 <= gsc["tbTop"] <= gsc["appBarBottom"] + 4, (
                f"Sticky guide reader toolbar not pinned below .app-bar ({vp_key}): {gsc}"
            )
            assert 28 <= gsc["tbHeight"] <= 64, f"Sticky guide reader toolbar should be a single compact row ({vp_key}): {gsc}"
            assert gsc["tbBottom"] <= gsc["winH"] and gsc["tbLeft"] >= 0 and gsc["tbRight"] <= gsc["winW"] + 1, (
                f"Sticky guide reader toolbar outside viewport ({vp_key}): {gsc}"
            )
            assert gsc["backBtnClickable"] is True, f"#btn-back-to-guides occluded while scrolled ({vp_key}): {gsc}"
            assert gsc["hashAfterBack"] == "#guides" and gsc["catalogAfterBack"] is True, (
                f"Browser Back from guide reader did not return to #guides catalog ({vp_key}): {gsc}"
            )
            assert gsc["hashAfterTabClick"] == "#guides" and gsc["catalogAfterTabClick"] is True, (
                f"Clicking #app-tab-guides from guide reader did not return to #guides catalog ({vp_key}): {gsc}"
            )
            if vp_key in ("vp375", "vp430"):
                mhc = vp.get("mobileHeaderCheck")
                assert mhc is not None, f"Missing mobileHeaderCheck ({vp_key})"
                assert 44 <= mhc["appBarHeightClosed"] <= 64, (
                    f"Mobile .app-bar should stay a single compact row <=64px ({vp_key}): {mhc}"
                )
                assert mhc["menuBtnHeight"] >= 40, f"Mobile menu button too small ({vp_key}): {mhc}"
                assert mhc["drawerOpened"] is True and mhc["drawerClosed"] is True, (
                    f"Mobile nav drawer did not open/close cleanly ({vp_key}): {mhc}"
                )
                assert mhc["drawerTabsVisible"] == 7, (
                    f"Expected all 7 tabs visible inside open mobile nav drawer ({vp_key}): {mhc}"
                )
            sp_entry = next((d for d in vp["dialogChecks"] if d["id"] == "sample-picker-dialog"), None)
            assert sp_entry is not None and sp_entry.get("cardCount") == 6, (
                f"Expected 6 sample scenario cards inside #sample-picker-dialog ({vp_key}): {sp_entry}"
            )
            for dlg in vp["dialogChecks"]:
                assert dlg["sw"] <= dlg["cw"], f"Horizontal modal overflow in {dlg['id']} ({vp_key}): {dlg}"
                assert dlg["left"] >= 0 and dlg["right"] <= dlg["winW"], f"Modal outside viewport in {dlg['id']} ({vp_key}): {dlg}"
                assert dlg.get("clippedSelects", []) == [], f"Clipped <select> option text in {dlg['id']} ({vp_key}): {dlg.get('clippedSelects')}"
                if dlg.get("closeW") is not None:
                    assert dlg["closeW"] >= 44 and dlg["closeH"] >= 44, f"Dialog close icon too small in {dlg['id']}: {dlg}"

            pm_edit = vp.get("portfolioManageEditCheck")
            assert pm_edit is not None and pm_edit["accountCheckboxCount"] > 0 and pm_edit["checkedDisabledCount"] > 0, (
                f"Expected populated primary account checklist in #portfolio-manage-dialog ({vp_key}): {pm_edit}"
            )
            assert pm_edit["sw"] <= pm_edit["cw"], f"Horizontal modal overflow in #portfolio-manage-dialog Edit ({vp_key}): {pm_edit}"
            assert pm_edit["left"] >= 0 and pm_edit["right"] <= pm_edit["winW"], (
                f"Modal #portfolio-manage-dialog Edit outside viewport ({vp_key}): {pm_edit}"
            )

            checked_pop_ids = {pop["id"] for pop in vp["popoverChecks"]}
            assert {
                "app-freshness-popover",
                "overview-run-rate-popover",
                "overview-debt-popover",
                "overview-upcoming-popover",
                "portfolio-execution-popover",
                "lifecycle-stage-popover",
                "proj-return-basis-popover",
                "ss-claiming-sweep-popover",
                "decum-cashflows-popover",
                "dollars-mode-popover",
            }.issubset(checked_pop_ids), f"Missing core popovers ({vp_key}): {checked_pop_ids}"

            ss_tbl = vp.get("ssSweepTableCheck")
            assert ss_tbl is not None and ss_tbl["rowCount"] == 9, (
                f"Expected all 9 claiming-age rows (62-70) in .ss-sweep-table-wrapper ({vp_key}): {ss_tbl}"
            )
            assert ss_tbl["scrollHeight"] <= ss_tbl["clientHeight"] + 2, (
                f"Expected uncapped .ss-sweep-table-wrapper with zero vertical scroll clipping ({vp_key}): {ss_tbl}"
            )

            accum_checks = vp["accumDualChecks"]
            assert vp["panelTitleLegendOverlaps"] == [], (
                f"Projections panel title overlapped Plotly legend ({vp_key}): {vp['panelTitleLegendOverlaps']}"
            )
            assert [c["stage"] for c in accum_checks] == [1, 2], (
                f"Expected 2-panel Accumulation checks for Stages 1 & 2 ({vp_key}): {accum_checks}"
            )
            for ac in accum_checks:
                if vp_key in ("vp375", "vp430", "vp768"):
                    assert ac["histTop"] >= ac["coneBottom"] - 2, (
                        f"Expected 1-col stacked Accumulation panels on <860px viewport ({vp_key}): {ac}"
                    )
                else:
                    assert ac["histLeft"] >= ac["coneRight"] - 2, (
                        f"Expected 2-col side-by-side Accumulation panels on desktop ({vp_key}): {ac}"
                    )
            for pop in vp["popoverChecks"]:
                assert pop["found"] is True, f"Missing popover {pop['id']} ({vp_key})"
                assert pop["attrVal"] == "auto", f"Popover must use popover='auto': {pop}"
                assert pop["opened"] is True and pop["closed"] is True, f"Popover toggle failed ({vp_key}): {pop}"
                assert pop["sw"] <= pop["cw"] + 1, f"Popover horizontal overflow ({vp_key}): {pop}"
                assert pop["left"] >= 0 and pop["right"] <= pop["winW"], f"Popover outside viewport ({vp_key}): {pop}"

            iso_dates = vp["registerIsoDates"]
            assert iso_dates["count"] > 0, f"Expected register ISO date cells ({vp_key})"
            assert iso_dates["nonNowrap"] == [], f"Register date cells missing nowrap ({vp_key}): {iso_dates['nonNowrap']}"
            assert iso_dates["wrapped"] == [], f"Wrapped ISO dates detected ({vp_key}): {iso_dates['wrapped']}"

            assert vp["settingsVisible"] is True, f"Settings panel failed to become visible ({vp_key})"
            gc = vp["guardrailsCheck"]
            assert gc is not None, f"Missing guardrailsCheck ({vp_key})"
            assert gc["wrapHiddenAfterDynamic"] is False, f"Guardrails wrap stayed hidden when dynamic ({vp_key}): {gc}"
            assert gc["wrapDisplay"] != "none", f"Guardrails wrap display remained none ({vp_key}): {gc}"
            assert gc["sw"] <= gc["cw"], f"Guardrails wrap horizontal overflow ({vp_key}): {gc}"
            assert gc["left"] >= 0 and gc["right"] <= gc["winW"], f"Guardrails wrap clipped viewport ({vp_key}): {gc}"
            assert len(gc["inputs"]) == 4, f"Expected 4 guardrail inputs ({vp_key}): {gc}"
            for ginp in gc["inputs"]:
                assert ginp["width"] > 0 and ginp["height"] >= 34, f"Guardrail input invalid size ({vp_key}): {ginp}"
                assert ginp["left"] >= 0 and ginp["right"] <= gc["winW"], f"Guardrail input clipped ({vp_key}): {ginp}"
            assert gc["restoredHidden"] is False, (
                f"Guardrails wrap must remain visible after restoring policy ({vp_key}): {gc}"
            )
            assert gc["restoredDisabled"] is (gc["prevPolicy"] != "dynamic"), (
                f"Guardrails inputs failed to restore disabled state ({vp_key}): {gc}"
            )
            min_tap_h = 40 if vp_key in ("vp375", "vp430") else 32
            assert vp["timeInputH"] >= 34, f"Time input tap height too small ({vp_key}): {vp['timeInputH']}"
            assert vp["saveProfileH"] >= min_tap_h, f"Primary submit button height too small ({vp_key}): {vp['saveProfileH']}"
            if vp["sleeveSelW"] is not None:
                assert vp["sleeveSelW"] >= 140, f"Sleeve select squished too narrow ({vp_key}): {vp['sleeveSelW']}"
    finally:
        chrome_proc.terminate()
        server.should_exit = True
        chrome_proc.wait(timeout=10)
        srv_thread.join(timeout=10)


def test_brand_stack_tax_vintage_amber_and_yahoo_status_chrome_viewports(
    tmp_db_path: Path, tmp_path: Path
) -> None:
    """
    Real headless Google Chrome (`CdpBrowser`) verification for brand stack, tax-year vintage,
    and Yahoo status across `375x812`, `1000x900`, and `1440x960` viewports:
      1. `.brand-title` remains single-line (`white-space: nowrap`) and `#brand-tax-year-subtitle`
         stacks directly beneath it adding `0px` horizontal width (`subRect.width <= titleRect.width + 0.5`).
      2. `0px` horizontal page overflow (`scrollWidth <= innerWidth`) and `0` extra KPI cards on `Overview`.
      3. `#app-freshness-popover` displays `#freshness-tax-year` (`2026 IRS / SSA / CMS`).
      4. `Settings` renders with `0px` horizontal overflow and zero FRED API key controls.
      5. `Projections` `#projections-tax-vintage-pill` + `#projections-tax-vintage-popover` (`popover="auto"`)
         renders neutral in `2026` and switches to `.badge-amber` with resolved `--eb-amber-*` custom-property
         computed styles when `user_today(user_timezone).year > STATUTORY_TAX_MODEL_YEAR` (`2027-01-15`),
         with `0` console/JS/CSP/HTTP errors.
    """
    from datetime import datetime, timezone

    from tests._golden_harness import pin_ebenezer_wall_clock
    from tests.e2e._cdp_helper import (
        CdpBrowser,
        LiveAppServer,
        ViewportSpec,
        find_chrome_binary,
        find_node_binary,
    )
    from ebenezer.config import CALC_MIN_MC_RUNS, STATUTORY_TAX_MODEL_YEAR
    from ebenezer.db.backup_io import import_backup_dict

    if not find_chrome_binary() or not find_node_binary():
        pytest.skip("Headless Google Chrome or Node.js is not available in this environment.")

    demo_payload = json.loads(
        (REPO_ROOT / "ebenezer" / "data" / "samples" / "demo_data.json").read_text(encoding="utf-8")
    )
    demo_payload["tables"]["user_profile"][0]["mc_runs"] = int(CALC_MIN_MC_RUNS)
    import_backup_dict(demo_payload, db_path=tmp_db_path, import_mode="replace")

    viewports = [
        ("vp375", ViewportSpec(375, 812, 2.0, True)),
        ("vp1000", ViewportSpec(1000, 900, 1.0, False)),
        ("vp1440", ViewportSpec(1440, 960, 1.0, False)),
    ]

    srv = LiveAppServer(app).start()
    browser: CdpBrowser | None = None
    try:
        browser = CdpBrowser(srv.base_url, tmp_path).start()
        for vp_key, vp_spec in viewports:
            browser.set_viewport(vp_spec)
            browser.goto("/#overview")
            browser.assert_clean(f"{vp_key}-overview")

            ov = browser.eval_js(
                """(async () => {
                    const titleEl = document.querySelector('.brand-title');
                    const subEl = document.getElementById('brand-tax-year-subtitle');
                    const titleCs = getComputedStyle(titleEl);
                    const titleRect = titleEl.getBoundingClientRect();
                    const subRect = subEl.getBoundingClientRect();

                    const freshPop = document.getElementById('app-freshness-popover');
                    freshPop.showPopover();
                    const freshTaxText = document.getElementById('freshness-tax-year')?.textContent || '';
                    const freshRect = freshPop.getBoundingClientRect();
                    freshPop.hidePopover();

                    const kpiTexts = Array.from(
                        document.querySelectorAll('#dashboard-grid .kpi-card, #dashboard-grid .metric-card')
                    ).map((el) => el.textContent || '');

                    const footerMailto = document.getElementById('footer-feedback-link')?.getAttribute('href') || '';
                    return {
                        winW: window.innerWidth,
                        docSW: document.documentElement.scrollWidth,
                        titleNowrap: titleCs.whiteSpace,
                        titleH: titleRect.height,
                        titleLineH: parseFloat(titleCs.lineHeight) || titleRect.height,
                        titleW: titleRect.width,
                        subW: subRect.width,
                        subTopMinusTitleBottom: subRect.top - titleRect.bottom,
                        subText: subEl.textContent || '',
                        freshTaxText,
                        freshInsideViewport: freshRect.left >= 0 && freshRect.right <= window.innerWidth,
                        hasTaxRulesKpiCard: kpiTexts.some((t) => t.includes('Tax Rules')),
                        footerMailto,
                    };
                })()""",
                await_promise=True,
            )
            assert ov["docSW"] <= ov["winW"], f"Horizontal overflow on Overview ({vp_key}): {ov}"
            assert ov["titleNowrap"] == "nowrap", f".brand-title must stay nowrap ({vp_key}): {ov}"
            assert ov["titleH"] <= ov["titleLineH"] * 1.5, f".brand-title wrapped onto 2 lines ({vp_key}): {ov}"
            assert ov["subW"] <= ov["titleW"] + 0.5, (
                f"#brand-tax-year-subtitle expanded brand-block horizontal width ({vp_key}): {ov}"
            )
            assert ov["subTopMinusTitleBottom"] >= -3.0, (
                f"#brand-tax-year-subtitle failed to stack beneath .brand-title ({vp_key}): {ov}"
            )
            assert ov["subText"] == f"{STATUTORY_TAX_MODEL_YEAR} Tax Rules"
            assert ov["freshTaxText"] == f"{STATUTORY_TAX_MODEL_YEAR} IRS / SSA / CMS"
            assert ov["freshInsideViewport"] is True, f"Freshness popover clipped ({vp_key}): {ov}"
            assert ov["hasTaxRulesKpiCard"] is False, f"Overview must have 0 extra Tax Rules KPI cards ({vp_key})"
            assert ov["footerMailto"].startswith("mailto:support@ebenezermoney.com?subject=")

            # Settings tab has zero FRED API key controls and zero horizontal overflow
            browser.goto("/#settings")
            st = browser.eval_js(
                """(() => ({
                    winW: window.innerWidth,
                    docSW: document.documentElement.scrollWidth,
                    hasFredFieldset: Boolean(document.getElementById('fred-api-key-fieldset')),
                    hasFredInput: Boolean(document.getElementById('fred-api-key-input')),
                }))()""",
            )
            assert st["docSW"] <= st["winW"], f"Horizontal overflow on Settings ({vp_key}): {st}"
            assert st["hasFredFieldset"] is False
            assert st["hasFredInput"] is False
            browser.assert_clean(f"{vp_key}-settings")

        # Future-year rollover (`2027-01-15T15:00:00Z` > `STATUTORY_TAX_MODEL_YEAR`):
        # verify `.badge-amber` computed `--eb-amber-*` token styles and native `popover="auto"` across all 3 viewports!
        future_instant = datetime(STATUTORY_TAX_MODEL_YEAR + 1, 1, 15, 15, 0, 0, tzinfo=timezone.utc)
        with pin_ebenezer_wall_clock(future_instant):
            for vp_key, vp_spec in viewports:
                browser.set_viewport(vp_spec)
                browser.goto("/#projections", reload=True)
                pj = browser.eval_js(
                    """(async () => {
                        await window.WC.api.refreshDashboard({ resetDirtyForms: true });
                        const pill = document.getElementById('projections-tax-vintage-pill');
                        const pop = document.getElementById('projections-tax-vintage-popover');
                        const probe = document.createElement('span');
                        probe.style.backgroundColor = 'var(--eb-amber-soft)';
                        probe.style.color = 'var(--eb-amber-text)';
                        probe.style.border = '1px solid var(--eb-amber-border)';
                        document.body.appendChild(probe);
                        const pillCs = getComputedStyle(pill);
                        const probeCs = getComputedStyle(probe);
                        const colorsMatchTokens = (
                            pillCs.backgroundColor === probeCs.backgroundColor &&
                            pillCs.color === probeCs.color &&
                            pillCs.borderTopColor === probeCs.borderTopColor
                        );
                        probe.remove();

                        pop.showPopover();
                        const popOpen = pop.matches(':popover-open');
                        const popRect = pop.getBoundingClientRect();
                        const popText = pop.textContent || '';
                        pop.hidePopover();

                        return {
                            winW: window.innerWidth,
                            docSW: document.documentElement.scrollWidth,
                            cls: pill?.getAttribute('class') || '',
                            state: pill?.getAttribute('data-tax-vintage-state') || '',
                            text: pill?.textContent || '',
                            colorsMatchTokens,
                            pillBg: pillCs.backgroundColor,
                            pillColor: pillCs.color,
                            popAttr: pop?.getAttribute('popover') || '',
                            popOpen,
                            popInsideViewport: popRect.left >= 0 && popRect.right <= window.innerWidth,
                            popText,
                        };
                    })()""",
                    await_promise=True,
                )
                assert pj["docSW"] <= pj["winW"], f"Horizontal overflow on Projections ({vp_key}): {pj}"
                assert pj["cls"] == "badge-amber", f"Expected .badge-amber in future year ({vp_key}): {pj}"
                assert pj["state"] == "amber"
                assert pj["text"] == f"{STATUTORY_TAX_MODEL_YEAR} Tax Rules"
                assert pj["colorsMatchTokens"] is True, (
                    f"Future-year pill computed colors failed to match --eb-amber-* tokens ({vp_key}): {pj}"
                )
                assert pj["popAttr"] == "auto" and pj["popOpen"] is True
                assert pj["popInsideViewport"] is True, f"Projections tax popover clipped ({vp_key}): {pj}"
                assert f"({STATUTORY_TAX_MODEL_YEAR + 1}) is later than the {STATUTORY_TAX_MODEL_YEAR}" in pj["popText"]
                browser.assert_clean(f"{vp_key}-projections-future")
    finally:
        if browser is not None:
            browser.close()
        srv.stop()


def test_settings_zero_post_footer_scroll_and_visible_app_version_across_viewports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Regression guard for:
      1. Zero blank vertical scroll past `.app-footer` on `#settings` when `#settings-categories-tbody`
         and `#settings-payee-rules-tbody` contain 80+ rows (`position: absolute` `.sr-only` spans
         contained within `.table-wrapper` and closed `details.eb-accordion` bodies hidden).
      2. Visible `APP_VERSION` rendered in `#footer-app-version` and `#freshness-app-version`.
      3. `#btn-data-portability-info` -> `#btn-copy-exit-converter-prompt` copies without error.
    """
    from tests.e2e._cdp_helper import (
        CdpBrowser,
        DESKTOP_VIEWPORT,
        LiveAppServer,
        MOBILE_VIEWPORT,
        find_chrome_binary,
        find_node_binary,
    )
    from ebenezer.config import APP_VERSION
    from ebenezer.database import init_database, upsert_category_rule, upsert_payee_rule

    if not find_chrome_binary() or not find_node_binary():
        pytest.skip("Headless Google Chrome or Node.js is not available in this environment.")

    data_dir = tmp_path / "settings_footer_scroll"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "household.db"
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))
    monkeypatch.setenv("EBENEZER_SNAPSHOT_PATH", str(data_dir / "snap.json"))
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_DISABLE_BACKGROUND_POLLING", "1")

    init_database(db_path=db_path)
    for idx in range(80):
        cat_key = f"imported_subcat_{idx:03d}"
        upsert_category_rule(cat_key, "discretionary", annual_max_dollars=600.0, db_path=db_path)
        upsert_payee_rule(f"payee_pat_{idx:03d}", cat_key, normalized_payee=f"Payee {idx}", db_path=db_path)

    srv = LiveAppServer(app).start()
    browser: CdpBrowser | None = None
    try:
        browser = CdpBrowser(srv.base_url, tmp_path).start()
        for vp_key, vp_spec in (("mobile_375", MOBILE_VIEWPORT), ("desktop_1440", DESKTOP_VIEWPORT)):
            browser.set_viewport(vp_spec)
            browser.goto("/#settings")
            st = browser.eval_js(
                """(async () => {
                    window.scrollTo(0, 0);
                    const footer = document.querySelector('.app-footer');
                    const footerBottomDoc = footer.getBoundingClientRect().bottom + window.scrollY;
                    const docScrollHeight = document.documentElement.scrollHeight;
                    const catRows = document.querySelectorAll('#settings-categories-tbody tr').length;
                    const footerVer = document.getElementById('footer-app-version')?.textContent?.trim() || '';
                    const freshVer = document.getElementById('freshness-app-version')?.textContent?.trim() || '';

                    document.getElementById('btn-data-portability-info').click();
                    const pop = document.getElementById('data-portability-popover');
                    const popOpen = Boolean(pop && pop.matches(':popover-open'));
                    document.getElementById('btn-copy-exit-converter-prompt').click();
                    await new Promise((r) => setTimeout(r, 120));
                    const noticeText = document.getElementById('ui-notice-banner')?.textContent?.trim() || '';
                    const noticeIsErr = Boolean(
                        document.getElementById('ui-notice-banner')?.classList.contains('is-error')
                    );
                    if (pop && pop.matches(':popover-open')) pop.hidePopover();

                    return {
                        winW: window.innerWidth,
                        docSW: document.documentElement.scrollWidth,
                        catRows,
                        footerBottomDoc,
                        docScrollHeight,
                        extraScrollPastFooterPx: docScrollHeight - footerBottomDoc,
                        footerVer,
                        freshVer,
                        popOpen,
                        noticeText,
                        noticeIsErr,
                    };
                })()""",
                await_promise=True,
            )
            assert st["docSW"] <= st["winW"], f"Horizontal overflow on Settings ({vp_key}): {st}"
            assert st["catRows"] >= 80, f"Expected >= 80 category rows ({vp_key}): {st}"
            assert st["extraScrollPastFooterPx"] <= 2.0, (
                f"Settings scrolled {st['extraScrollPastFooterPx']}px past .app-footer ({vp_key}): {st}"
            )
            assert st["footerVer"] == f"Ebenezer Money v{APP_VERSION}"
            assert st["freshVer"] == f"v{APP_VERSION}"
            assert st["popOpen"] is True
            assert "unavailable" not in st["noticeText"].lower(), f"Exit prompt unavailable ({vp_key}): {st}"
            browser.assert_clean(f"{vp_key}-settings-footer-and-version")
    finally:
        if browser is not None:
            browser.close()
        srv.stop()


