"""
Zero-FastAPI Static-Server Headless Chrome E2E Suite (`ebenezermoney.com` Static Demo).

Serves `build_static_demo(..., preset_mode="minimal")` over Python's stdlib
`http.server.ThreadingHTTPServer` + `SimpleHTTPRequestHandler` (zero FastAPI, zero Uvicorn,
zero SQLite) with `STRICT_CONTENT_SECURITY_POLICY` and HTTP 405 enforcement on non-GET/HEAD
methods, driving headless Chrome via `CdpBrowser` across `375×812`, `1000×900`, and `1440×960`.
"""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from typing import Dict, List, Tuple

import pytest

from scripts.build_static_demo import build_static_demo
from scripts.static_site_pages import GITHUB_REPO_URL
from tests.e2e._cdp_helper import DESKTOP_VIEWPORT, MOBILE_VIEWPORT, CdpBrowser, ViewportSpec
from ebenezer.network_access import STRICT_CONTENT_SECURITY_POLICY

pytestmark = pytest.mark.gui

TABLET_1000_VIEWPORT = ViewportSpec(1000, 900, 1.0, False)
BRIDGE_PORTFOLIO_ID = "eeb482cd-591e-4409-92cd-bea5dc015549"
REQUIRED_BANNER_TEXT = (
    "Live Interactive Demo — 6 pre-rendered sample households (read-only). "
    "Get free on GitHub or inspect the architecture."
)


class _StrictStaticDemoHandler(SimpleHTTPRequestHandler):
    """Static-only file handler attaching strict CSP headers and logging every HTTP request."""

    request_log: List[Tuple[str, str, int]]
    log_lock: threading.Lock

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", STRICT_CONTENT_SECURITY_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_response(self, code: int, message: str | None = None) -> None:
        with self.log_lock:
            self.request_log.append((str(self.command).upper(), str(self.path), int(code)))
        super().send_response(code, message)

    def _reject_mutation(self) -> None:
        body = b'{"detail":"Static demo server rejects non-GET requests."}'
        self.send_response(405)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        self._reject_mutation()

    def do_PUT(self) -> None:  # noqa: N802
        self._reject_mutation()

    def do_PATCH(self) -> None:  # noqa: N802
        self._reject_mutation()

    def do_DELETE(self) -> None:  # noqa: N802
        self._reject_mutation()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture(scope="module")
def static_demo_http_server(
    tmp_path_factory: pytest.TempPathFactory,
) -> Tuple[str, List[Tuple[str, str, int]], Path]:
    bundle_dir = tmp_path_factory.mktemp("static_demo_e2e") / "site"
    build_static_demo(output_dir=bundle_dir, preset_mode="minimal", clean=True)

    req_log: List[Tuple[str, str, int]] = []
    req_lock = threading.Lock()

    class _BoundHandler(_StrictStaticDemoHandler):
        request_log = req_log
        log_lock = req_lock

    handler_cls = partial(_BoundHandler, directory=str(bundle_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = int(httpd.server_address[1])
    thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
        name=f"eb-static-demo-httpd-{port}",
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", req_log, bundle_dir
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)


def _assert_sorr_scorecard_coupling(browser: CdpBrowser, scenario_label: str) -> None:
    """Gate 4: Verify `#sorr-shock-select` updates `.sorr-active-banner`, header note, and Scorecard rows."""
    shock_opts = browser.eval_js(
        "Array.from(document.querySelectorAll('#sorr-shock-select option')).map(o => o.value)"
    )
    shock_id = next((v for v in shock_opts if v and v != "none"), "")
    assert shock_id != "", f"[{scenario_label}] Expected non-none shock option in #sorr-shock-select: {shock_opts}"

    browser.set_value("#sorr-shock-select", shock_id)
    browser.wait_for(
        "Boolean(document.querySelector('.sorr-active-banner') && document.querySelector('[data-scorecard-sorr-note=\"true\"]'))",
        desc=f"[{scenario_label}] SORR banner and scorecard active-shock note rendered",
    )

    coupling = browser.eval_js(
        """(() => {
            const P = window.WC.projections;
            const state = P.getEffectiveProjectionsPayload(window.WC.state.payload);
            const dec = state?.widgets?.decumulation_tax_projection || {};
            const view = P.getActiveDecumulationView(dec, state);
            const sorrList = Array.isArray(view.sorr?.scenarios) ? view.sorr.scenarios : [];
            const shockId = P.state.SORR_SHOCK_ID;
            const baselineSorr = sorrList.find((sc) => sc && sc.id === "none") || null;
            const activeSorr = sorrList.find((sc) => sc && sc.id === shockId) || null;
            const { currency: fmtCurrency, signedCurrency: fmtSignedCurrency, pct: fmtPct } = window.WC.fmt;

            const banner = document.querySelector(".sorr-active-banner");
            const deltaSpan = banner ? banner.querySelector(".sorr-baseline-delta") : null;
            const noteEl = document.querySelector('[data-scorecard-sorr-note="true"]');
            const rows = Array.from(document.querySelectorAll(".scorecard-table tbody tr"));
            const survRow = rows.find((tr) => (tr.querySelector("th")?.textContent || "").includes("Plan Survival %"));
            const grossRow = rows.find((tr) => (tr.querySelector("th")?.textContent || "").includes("Ending Gross Wealth"));

            let expectedSurvDelta = "";
            let expectedP10Delta = "";
            let expectedMedDelta = "";
            if (activeSorr && baselineSorr) {
                const dPp = Number(activeSorr.survival_rate_pct) - Number(baselineSorr.survival_rate_pct);
                expectedSurvDelta = Math.abs(dPp) < 0.05 ? "0.0 pp" : `${dPp > 0 ? "+" : "-"}${Math.abs(dPp).toFixed(1)} pp`;
                expectedP10Delta = fmtSignedCurrency(Math.round(Number(activeSorr.p10_terminal_wealth)) - Math.round(Number(baselineSorr.p10_terminal_wealth)));
                expectedMedDelta = fmtSignedCurrency(Math.round(Number(activeSorr.median_terminal_wealth)) - Math.round(Number(baselineSorr.median_terminal_wealth)));
            }

            return {
                shockId,
                hasActiveSorr: Boolean(activeSorr),
                hasBaselineSorr: Boolean(baselineSorr),
                activeLabel: activeSorr ? String(activeSorr.label || "") : "",
                expectedSurvPct: activeSorr ? fmtPct(activeSorr.survival_rate_pct, 1) : "",
                expectedBaseSurvPct: baselineSorr ? fmtPct(baselineSorr.survival_rate_pct, 1) : "",
                expectedShockMed: activeSorr ? fmtCurrency(activeSorr.median_terminal_wealth) : "",
                expectedBaseMed: baselineSorr ? fmtCurrency(baselineSorr.median_terminal_wealth) : "",
                expectedSurvDelta,
                expectedP10Delta,
                expectedMedDelta,
                bannerText: banner ? banner.textContent.replace(/\\s+/g, " ").trim() : "",
                deltaText: deltaSpan ? deltaSpan.textContent.replace(/\\s+/g, " ").trim() : "",
                noteText: noteEl ? noteEl.textContent.replace(/\\s+/g, " ").trim() : "",
                survModeledCellText: survRow ? (survRow.querySelectorAll("td")[0]?.textContent || "").replace(/\\s+/g, " ").trim() : "",
                grossHeaderText: grossRow ? (grossRow.querySelector("th")?.textContent || "").replace(/\\s+/g, " ").trim() : "",
            };
        })()"""
    )

    assert coupling["hasActiveSorr"] and coupling["hasBaselineSorr"], f"[{scenario_label}] Missing SORR data: {coupling}"
    assert coupling["activeLabel"] in coupling["bannerText"], f"[{scenario_label}] Banner missing label: {coupling}"
    assert "vs. Baseline:" in coupling["deltaText"], f"[{scenario_label}] Banner missing vs. Baseline delta: {coupling}"
    assert coupling["expectedSurvDelta"] in coupling["deltaText"], f"[{scenario_label}] Survival pp delta mismatch: {coupling}"
    assert coupling["expectedP10Delta"] in coupling["deltaText"], f"[{scenario_label}] 10th pct delta mismatch: {coupling}"
    assert coupling["expectedMedDelta"] in coupling["deltaText"], f"[{scenario_label}] Median delta mismatch: {coupling}"
    assert coupling["activeLabel"] in coupling["noteText"], f"[{scenario_label}] Scorecard header note missing shock label: {coupling}"
    assert coupling["expectedSurvPct"] in coupling["survModeledCellText"], f"[{scenario_label}] Plan Survival % missing shocked rate: {coupling}"
    assert f"(baseline {coupling['expectedBaseSurvPct']})" in coupling["survModeledCellText"], (
        f"[{scenario_label}] Plan Survival % missing baseline comparison: {coupling}"
    )
    expected_gross_sub = f"Shock MC 50th: {coupling['expectedShockMed']} (baseline {coupling['expectedBaseMed']})"
    assert expected_gross_sub in coupling["grossHeaderText"], (
        f"[{scenario_label}] Ending Gross Wealth missing '{expected_gross_sub}': {coupling}"
    )

    browser.set_value("#sorr-shock-select", "none")
    browser.wait_for(
        "!document.querySelector('.sorr-active-banner') && !document.querySelector('[data-scorecard-sorr-note=\"true\"]')",
        desc=f"[{scenario_label}] SORR banner and scorecard shock note cleared on reset to none",
    )


def _assert_spending_popovers_parity(browser: CdpBrowser, label_prefix: str) -> None:
    """Gate 5: Verify $1-exact spending popover arithmetic parity across desktop (1440x960) and mobile (375x812)."""
    for vp in (DESKTOP_VIEWPORT, MOBILE_VIEWPORT):
        browser.set_viewport(vp)
        vp_tag = f"{label_prefix} {vp.width}x{vp.height}"

        # 1. Overview `#overview-run-rate-popover`
        browser.navigate_tab("overview")
        browser.wait_for(
            "Boolean(document.getElementById('btn-overview-run-rate-info') && document.getElementById('overview-core-living-row'))",
            desc=f"[{vp_tag}] Overview run-rate info button and Core living row rendered",
        )
        browser.click("#btn-overview-run-rate-info")
        ov_data = browser.eval_js(
            """(() => {
                const pop = document.getElementById("overview-run-rate-popover");
                const isOpen = Boolean(pop && (pop.matches(":popover-open") || pop.hasAttribute("data-popover-fallback-open")));
                const coreRowVal = document.querySelector("#overview-core-living-row strong")?.textContent || "";
                const rows = Array.from(pop?.querySelectorAll(".app-freshness-list .app-freshness-row") || []).map((r) => ({
                    label: (r.querySelector("span")?.textContent || "").trim(),
                    raw: (r.querySelector("strong")?.textContent || "").trim(),
                }));
                const rect = pop ? pop.getBoundingClientRect() : null;
                return {
                    isOpen,
                    coreRowVal,
                    rows,
                    rectRight: rect ? rect.right : -1,
                    rectLeft: rect ? rect.left : -1,
                    innerWidth: window.innerWidth,
                };
            })()"""
        )
        assert ov_data["isOpen"] is True, f"[{vp_tag}] #overview-run-rate-popover did not open: {ov_data}"
        assert 0 <= ov_data["rectLeft"] and ov_data["rectRight"] <= ov_data["innerWidth"] + 1, (
            f"[{vp_tag}] #overview-run-rate-popover clipped outside viewport: {ov_data}"
        )
        browser.assert_no_horizontal_overflow(f"{vp_tag} overview-run-rate-popover open")
        ov_rows = ov_data["rows"]
        assert len(ov_rows) >= 3 and ov_rows[-1]["label"] == "Normalized annual outflows", (
            f"[{vp_tag}] Unexpected Overview popover rows: {ov_rows}"
        )
        parse_dollars = lambda s: int(s.replace("$", "").replace(",", "").replace("/yr", "").strip())
        ov_constituent_sum = sum(parse_dollars(r["raw"]) for r in ov_rows[:-1])
        ov_total = parse_dollars(ov_rows[-1]["raw"])
        assert abs(ov_constituent_sum - ov_total) <= 1, (
            f"[{vp_tag}] Overview popover sum {ov_constituent_sum} != total {ov_total}: {ov_rows}"
        )
        assert parse_dollars(ov_rows[0]["raw"]) == parse_dollars(ov_data["coreRowVal"]), (
            f"[{vp_tag}] Overview card Core living expenses {ov_data['coreRowVal']} != popover {ov_rows[0]}"
        )
        browser.press_key("Escape", code="Escape", key_code=27)
        browser.wait_for(
            "!document.getElementById('overview-run-rate-popover')?.matches(':popover-open')",
            desc=f"[{vp_tag}] #overview-run-rate-popover closed via Escape",
        )

        # 2. Projections: `#fi-spending-breakdown-popover`, `#fi-gap-spending-popover` (when rendered), and `#scorecard-spending-popover`
        browser.navigate_tab("projections")
        browser.wait_for(
            "Boolean(document.getElementById('btn-scorecard-spending-info'))",
            desc=f"[{vp_tag}] Projections scorecard spending info button rendered",
        )

        for btn_id, pop_id in (
            ("btn-fi-spending-info", "fi-spending-breakdown-popover"),
            ("btn-fi-gap-spending-info", "fi-gap-spending-popover"),
        ):
            is_present = browser.eval_js(f"Boolean(document.getElementById({btn_id!r}))")
            if label_prefix == "demo_data":
                assert is_present is True, (
                    f"[{vp_tag}] Expected #{btn_id} to be unconditionally rendered on demo_data"
                )
            elif not is_present:
                assert label_prefix == "early_retiree_aca_bridge", (
                    f"[{vp_tag}] Unexpected missing #{btn_id} on {label_prefix}"
                )
                continue
            browser.click(f"#{btn_id}")
            fi_data = browser.eval_js(
                f"""(() => {{
                    const pop = document.getElementById({pop_id!r});
                    const isOpen = Boolean(pop && (pop.matches(":popover-open") || pop.hasAttribute("data-popover-fallback-open")));
                    const rows = Array.from(pop?.querySelectorAll(".app-freshness-list .app-freshness-row") || []).map((r) => ({{
                        label: (r.querySelector("span")?.textContent || "").trim(),
                        raw: (r.querySelector("strong")?.textContent || "").trim(),
                    }}));
                    const gapText = document.getElementById("fi-retirement-age-gap-callout")?.textContent || "";
                    const rect = pop ? pop.getBoundingClientRect() : null;
                    return {{
                        isOpen,
                        rows,
                        gapText,
                        rectLeft: rect ? rect.left : -1,
                        rectRight: rect ? rect.right : -1,
                        innerWidth: window.innerWidth,
                    }};
                }})()"""
            )
            assert fi_data["isOpen"] is True, f"[{vp_tag}] #{pop_id} did not open: {fi_data}"
            assert 0 <= fi_data["rectLeft"] and fi_data["rectRight"] <= fi_data["innerWidth"] + 1, (
                f"[{vp_tag}] #{pop_id} clipped outside viewport: {fi_data}"
            )
            browser.assert_no_horizontal_overflow(f"{vp_tag} {pop_id} open")
            fi_rows = fi_data["rows"]
            assert len(fi_rows) >= 2 and fi_rows[-1]["label"] == "Modeled FI spending", (
                f"[{vp_tag}] Unexpected #{pop_id} rows: {fi_rows}"
            )
            fi_sum = sum(parse_dollars(r["raw"]) for r in fi_rows[:-1])
            fi_total = parse_dollars(fi_rows[-1]["raw"])
            assert abs(fi_sum - fi_total) <= 1, (
                f"[{vp_tag}] #{pop_id} sum {fi_sum} != total {fi_total}: {fi_rows}"
            )
            if pop_id == "fi-gap-spending-popover":
                assert fi_rows[-1]["raw"] in fi_data["gapText"], (
                    f"[{vp_tag}] #fi-gap-spending-popover total {fi_rows[-1]['raw']} missing from callout text"
                )
            browser.press_key("Escape", code="Escape", key_code=27)
            browser.wait_for(
                f"!document.getElementById({pop_id!r})?.matches(':popover-open')",
                desc=f"[{vp_tag}] #{pop_id} closed via Escape",
            )

        browser.click("#btn-scorecard-spending-info")
        sc_data = browser.eval_js(
            """(() => {
                const pop = document.getElementById("scorecard-spending-popover");
                const isOpen = Boolean(pop && (pop.matches(":popover-open") || pop.hasAttribute("data-popover-fallback-open")));
                const lists = Array.from(pop?.querySelectorAll(".app-freshness-list") || []).map((lst) =>
                    Array.from(lst.querySelectorAll(".app-freshness-row")).map((r) => ({
                        label: (r.querySelector("span")?.textContent || "").trim(),
                        raw: (r.querySelector("strong")?.textContent || "").trim(),
                    }))
                );
                const rows = Array.from(document.querySelectorAll(".scorecard-table tbody tr"));
                const spendRow = rows.find((tr) => (tr.querySelector("th")?.textContent || "").includes("Annual Retirement Spending"));
                const spendCell = spendRow ? spendRow.querySelectorAll("td")[0] : null;
                const spendCellText = (spendCell?.textContent || "").replace(/\\s+/g, " ").trim();
                const spendCellMed = (spendCell?.querySelector("strong")?.textContent || "").trim();
                const spendingPolicy = String(window.WC?.state?.payload?.user_profile?.spending_policy || "fixed").toLowerCase();
                const rect = pop ? pop.getBoundingClientRect() : null;
                return {
                    isOpen,
                    lists,
                    spendCellText,
                    spendCellMed,
                    spendingPolicy,
                    rectLeft: rect ? rect.left : -1,
                    rectRight: rect ? rect.right : -1,
                    innerWidth: window.innerWidth,
                };
            })()"""
        )
        assert sc_data["isOpen"] is True, f"[{vp_tag}] #scorecard-spending-popover did not open: {sc_data}"
        assert 0 <= sc_data["rectLeft"] and sc_data["rectRight"] <= sc_data["innerWidth"] + 1, (
            f"[{vp_tag}] #scorecard-spending-popover clipped outside viewport: {sc_data}"
        )
        browser.assert_no_horizontal_overflow(f"{vp_tag} scorecard-spending-popover open")
        assert len(sc_data["lists"]) >= 1, f"[{vp_tag}] Expected at least 1 breakdown list in #scorecard-spending-popover"
        for lst in sc_data["lists"]:
            assert len(lst) >= 2 and lst[0]["label"] == "Base retirement living", (
                f"[{vp_tag}] Unexpected scorecard breakdown list: {lst}"
            )
            lst_sum = sum(parse_dollars(r["raw"]) for r in lst[:-1])
            lst_total = parse_dollars(lst[-1]["raw"])
            assert abs(lst_sum - lst_total) <= 1, (
                f"[{vp_tag}] Scorecard popover sum {lst_sum} != total {lst_total}: {lst}"
            )
        typ_total = parse_dollars(sc_data["lists"][0][-1]["raw"])
        med_cell_val = parse_dollars(sc_data["spendCellMed"])
        if sc_data["spendingPolicy"] != "dynamic":
            assert abs(typ_total - med_cell_val) <= 1, (
                f"[{vp_tag}] Scorecard popover typical year {typ_total} != Scorecard median {med_cell_val}"
            )
        if len(sc_data["lists"]) >= 2:
            peak_total = parse_dollars(sc_data["lists"][1][-1]["raw"])
            max_cell_val = parse_dollars(sc_data["spendCellText"].split("/")[-1])
            assert abs(peak_total - max_cell_val) <= 1, (
                f"[{vp_tag}] Scorecard popover peak year {peak_total} != Scorecard max {max_cell_val}"
            )
        browser.press_key("Escape", code="Escape", key_code=27)
        browser.wait_for(
            "!document.getElementById('scorecard-spending-popover')?.matches(':popover-open')",
            desc=f"[{vp_tag}] #scorecard-spending-popover closed via Escape",
        )


def test_e2e_static_demo_zero_backend_all_tabs_viewports_and_readonly_guards(
    static_demo_http_server: Tuple[str, List[Tuple[str, str, int]], Path],
    tmp_path: Path,
) -> None:
    base_url, req_log, _ = static_demo_http_server
    browser = CdpBrowser(base_url=base_url, tmp_dir=tmp_path).start()
    try:
        # 1. Cold boot without auto-dismissing onboarding: verify Welcome Wizard stays closed,
        #    CSP violation monitor is attached, and banner renders across 375x812, 1000x900, 1440x960.
        for vp in (MOBILE_VIEWPORT, TABLET_1000_VIEWPORT, DESKTOP_VIEWPORT):
            browser.set_viewport(vp)
            if vp == MOBILE_VIEWPORT:
                browser.goto("/demo/", wait_ready=True, dismiss_onboarding=False)
                browser.eval_js(
                    """(() => {
                        window.__wcCspViolations = [];
                        document.addEventListener("securitypolicyviolation", (e) => {
                            window.__wcCspViolations.push(e.violatedDirective + ":" + e.blockedURI);
                        });
                        return true;
                    })()"""
                )
            boot_info = browser.eval_js(
                """(() => {
                    const wiz = document.getElementById("welcome-wizard-dialog");
                    const banner = document.getElementById("static-demo-banner");
                    const appBar = document.querySelector(".app-bar");
                    const menuBtn = document.getElementById("btn-mobile-menu");
                    const br = banner ? banner.getBoundingClientRect() : null;
                    const ar = appBar ? appBar.getBoundingClientRect() : null;
                    const h1Nodes = Array.from(document.querySelectorAll("h1"));
                    const bannerH1 = banner ? banner.querySelector("h1") : null;
                    return {
                        isStaticDemo: Boolean(window.WC && window.WC.isStaticDemo && window.WC.isStaticDemo()),
                        wizardOpen: Boolean(wiz && wiz.open),
                        bannerHidden: Boolean(!banner || banner.hidden),
                        bannerDisplay: banner ? getComputedStyle(banner).display : "none",
                        bannerText: banner ? banner.textContent.replace(/\\s+/g, " ").trim() : "",
                        bannerBottom: br ? br.bottom : -1,
                        appBarTop: ar ? ar.top : -1,
                        appBarBg: appBar ? getComputedStyle(appBar).backgroundColor : "",
                        menuBtnBg: menuBtn ? getComputedStyle(menuBtn).backgroundColor : "",
                        menuBtnVisible: Boolean(menuBtn && getComputedStyle(menuBtn).display !== "none"),
                        h1Count: h1Nodes.length,
                        bannerH1Text: bannerH1 ? bannerH1.textContent.replace(/\\s+/g, " ").trim() : "",
                    };
                })()"""
            )
            assert boot_info["isStaticDemo"] is True
            assert boot_info["wizardOpen"] is False, "Welcome Wizard must not auto-open in static_demo"
            assert boot_info["bannerHidden"] is False and boot_info["bannerDisplay"] != "none"
            assert REQUIRED_BANNER_TEXT in boot_info["bannerText"]
            assert boot_info["h1Count"] == 1 and "Live Interactive Demo" in boot_info["bannerH1Text"], (
                f"Expected strictly 1 visible banner <h1> on /demo/, got {boot_info}"
            )
            assert boot_info["bannerBottom"] <= boot_info["appBarTop"] + 1, (
                f"Expected #static-demo-banner above .app-bar, got {boot_info}"
            )
            if vp == MOBILE_VIEWPORT:
                assert boot_info["menuBtnVisible"] is True
                assert boot_info["menuBtnBg"] != boot_info["appBarBg"], (
                    f"Mobile Menu button should have distinct accent contrast from .app-bar: {boot_info}"
                )
            browser.assert_no_horizontal_overflow(f"overview boot {vp.width}x{vp.height}")
            browser.assert_clean(f"overview boot {vp.width}x{vp.height}")

        # 2. Hash alias `#portfolio` -> `Portfolios` tab + Overview interactive controls
        browser.goto("/demo/#portfolio", wait_ready=True, dismiss_onboarding=False)
        assert browser.eval_js("window.WC.getActiveTab()") == "portfolios"
        browser.assert_no_horizontal_overflow("hash #portfolio -> portfolios")

        browser.navigate_tab("overview")
        browser.click('[data-nw-history-range="1y"]')
        browser.click('[data-sankey-preset="prior_yr"]')
        browser.click('[data-sankey-preset="ytd"]')
        ytd_start_before = browser.eval_js("document.getElementById('sankey-start-date')?.value || ''")
        assert ytd_start_before != ""
        browser.set_value("#sankey-start-date", "2026-02-15")
        sankey_guard = browser.eval_js(
            """(() => {
                const ytdBtn = document.querySelector('[data-sankey-preset="ytd"]');
                const startEl = document.getElementById("sankey-start-date");
                const notice = document.getElementById("ui-notice-banner");
                return {
                    ytdActive: Boolean(ytdBtn && ytdBtn.classList.contains("is-active")),
                    startVal: startEl ? startEl.value : "",
                    noticeHidden: Boolean(!notice || notice.hidden),
                    noticeIsError: Boolean(notice && notice.classList.contains("is-error")),
                };
            })()"""
        )
        assert sankey_guard["ytdActive"] is True, "YTD pill must remain .is-active on custom Sankey date attempt"
        assert sankey_guard["startVal"] == ytd_start_before
        assert sankey_guard["noticeHidden"] is False and sankey_guard["noticeIsError"] is False
        browser.assert_no_horizontal_overflow("overview interactive presets")
        browser.assert_clean("overview interactive presets")

        # 3. `Accounts`: search, sort, CSV export, and read-only mutation block (`+ Add entry`)
        browser.navigate_tab("accounts")
        browser.wait_for(
            "document.querySelectorAll('#register-tx-tbody tr').length >= 10",
            desc="accounts register rows rendered",
        )
        browser.assert_single_line_iso_dates()
        browser.set_value("#register-search-input", "VTI")
        browser.wait_for(
            """(() => {
                const rows = document.querySelectorAll('#register-tx-tbody tr');
                return rows.length >= 1 && rows.length < 100;
            })()""",
            desc="filtered register rows for VTI",
        )
        browser.click('button[data-sort-register="amount"]')
        browser.click("#btn-register-export-csv")
        browser.set_value("#register-search-input", "")
        browser.wait_for(
            "document.querySelectorAll('#register-tx-tbody tr').length >= 10",
            desc="unfiltered register rows restored",
        )

        browser.click("#btn-add-register-entry")
        tx_block = browser.eval_js(
            """(() => {
                const dlg = document.getElementById("transaction-add-dialog");
                const notice = document.getElementById("ui-notice-banner");
                return {
                    dialogOpen: Boolean(dlg && dlg.open),
                    noticeHidden: Boolean(!notice || notice.hidden),
                    noticeIsError: Boolean(notice && notice.classList.contains("is-error")),
                    noticeText: notice ? notice.textContent.trim() : "",
                };
            })()"""
        )
        assert tx_block["dialogOpen"] is False
        assert tx_block["noticeHidden"] is False and tx_block["noticeIsError"] is False
        assert "read-only" in tx_block["noticeText"].lower()

        browser.click("[data-reconcile-account]")
        rec_block = browser.eval_js(
            """(() => {
                const notice = document.getElementById("ui-notice-banner");
                return {
                    anyOpenDialog: Boolean(document.querySelector("dialog[open]")),
                    noticeHidden: Boolean(!notice || notice.hidden),
                    noticeIsError: Boolean(notice && notice.classList.contains("is-error")),
                };
            })()"""
        )
        assert rec_block["anyOpenDialog"] is False
        assert rec_block["noticeHidden"] is False and rec_block["noticeIsError"] is False

        # Scrolled-down viewport check: `#static-demo-banner` scrolls off cleanly above `.app-bar`,
        # while sticky `.app-bar` and `#ui-notice-banner` remain visible inside the current viewport.
        scrolled_tx_id = browser.eval_js(
            """(() => {
                const notice = document.getElementById("ui-notice-banner");
                if (notice) notice.hidden = true;
                window.scrollTo(0, 500);
                for (const btn of document.querySelectorAll("#register-tx-tbody [data-edit-tx]")) {
                    const r = btn.getBoundingClientRect();
                    if (r.top >= 200 && r.bottom <= window.innerHeight - 24 && r.width > 0 && r.height > 0) {
                        return btn.getAttribute("data-edit-tx");
                    }
                }
                return null;
            })()"""
        )
        assert scrolled_tx_id is not None, "Expected a visible [data-edit-tx] row button while scrolled to y=500"
        browser.click(f'#register-tx-tbody [data-edit-tx="{scrolled_tx_id}"]')
        scrolled_rects = browser.eval_js(
            """(() => {
                const banner = document.getElementById("static-demo-banner");
                const appBar = document.querySelector(".app-bar");
                const appBarInner = document.querySelector(".app-bar-inner");
                const notice = document.getElementById("ui-notice-banner");
                const br = banner ? banner.getBoundingClientRect() : null;
                const ar = appBar ? appBar.getBoundingClientRect() : null;
                const ir = appBarInner ? appBarInner.getBoundingClientRect() : null;
                const nr = notice ? notice.getBoundingClientRect() : null;
                return {
                    scrollY: window.scrollY,
                    innerHeight: window.innerHeight,
                    anyOpenDialog: Boolean(document.querySelector("dialog[open]")),
                    bannerVisible: Boolean(banner && !banner.hidden && br && br.height > 0),
                    bannerBottom: br ? br.bottom : 999,
                    appBarTop: ar ? ar.top : -1,
                    appBarInnerBottom: ir ? ir.bottom : -1,
                    noticeVisible: Boolean(notice && !notice.hidden && nr && nr.height > 0),
                    noticeIsError: Boolean(notice && notice.classList.contains("is-error")),
                    noticeTop: nr ? nr.top : -1,
                    noticeBottom: nr ? nr.bottom : -1,
                    noticeText: notice ? notice.textContent.trim() : "",
                };
            })()"""
        )
        assert scrolled_rects["scrollY"] > 150, f"Expected scrolled-down page (scrollY > 150), got {scrolled_rects}"
        assert scrolled_rects["anyOpenDialog"] is False
        assert scrolled_rects["bannerVisible"] is True
        assert scrolled_rects["bannerBottom"] <= 0, (
            f"Expected non-sticky #static-demo-banner to scroll out of view, got {scrolled_rects}"
        )
        assert -1 <= scrolled_rects["appBarTop"] <= 1, f"Expected sticky .app-bar pinned at top, got {scrolled_rects}"
        assert scrolled_rects["noticeVisible"] is True and scrolled_rects["noticeIsError"] is False
        assert scrolled_rects["noticeTop"] >= scrolled_rects["appBarInnerBottom"] - 1
        assert scrolled_rects["noticeBottom"] <= scrolled_rects["innerHeight"]
        assert (
            scrolled_rects["noticeText"]
            == "Read-only in static showcase — use the top-bar household switcher to explore all 6 pre-rendered scenarios."
        )
        static_tx_parity = browser.eval_js(
            """(async () => {
                const notice = document.getElementById("ui-notice-banner");
                const pe = notice ? getComputedStyle(notice).pointerEvents : "";
                const pRes = await window.WC.api.request("/api/transactions?portfolio_id=primary&limit=500");
                const allInvOnly = (pRes.transactions || []).every((t) =>
                    ["taxable", "traditional", "roth", "hsa"].includes(String(t.account_type || "").toLowerCase())
                );
                const exRes = await window.WC.api.request("/api/transactions?category=exact:groceries&limit=500");
                const plainRes = await window.WC.api.request("/api/transactions?category=groceries&limit=500");
                return {
                    noticePointerEvents: pe,
                    portfolioPrimaryCount: Number(pRes.total_count || 0),
                    allInvOnly,
                    exactCatCount: Number(exRes.total_count || 0),
                    exactMatchesPlain: Number(exRes.total_count || 0) === Number(plainRes.total_count || 0),
                };
            })()""",
            await_promise=True,
        )
        assert static_tx_parity["noticePointerEvents"] == "none"
        assert static_tx_parity["portfolioPrimaryCount"] > 0 and static_tx_parity["allInvOnly"] is True
        assert static_tx_parity["exactCatCount"] > 0 and static_tx_parity["exactMatchesPlain"] is True
        browser.assert_no_horizontal_overflow("accounts tab scrolled sticky toast")
        browser.eval_js("window.scrollTo(0, 0)")
        browser.assert_no_horizontal_overflow("accounts tab")
        browser.assert_clean("accounts tab")

        # 4. `Portfolios`: switch to Bridge Brokerage, click active pill & save-strategy guards, 5Y/1Y & trades
        browser.navigate_tab("portfolios")
        browser.click(f'[data-select-portfolio-id="{BRIDGE_PORTFOLIO_ID}"]')
        browser.wait_for(
            f"window.WC.portfolios.state.ACTIVE_PORTFOLIO_ID === {BRIDGE_PORTFOLIO_ID!r}",
            desc="Bridge Brokerage active",
        )
        browser.click(f'[data-select-portfolio-id="{BRIDGE_PORTFOLIO_ID}"]')
        active_pill_block = browser.eval_js(
            """(() => {
                const dlg = document.getElementById("portfolio-manage-dialog");
                const notice = document.getElementById("ui-notice-banner");
                return {
                    manageDialogOpen: Boolean(dlg && dlg.open),
                    anyOpenDialog: Boolean(document.querySelector("dialog[open]")),
                    noticeHidden: Boolean(!notice || notice.hidden),
                    noticeIsError: Boolean(notice && notice.classList.contains("is-error")),
                };
            })()"""
        )
        assert active_pill_block["manageDialogOpen"] is False and active_pill_block["anyOpenDialog"] is False
        assert active_pill_block["noticeHidden"] is False and active_pill_block["noticeIsError"] is False

        if not browser.eval_js("Boolean(document.getElementById('portfolio-strategy-accordion')?.open)"):
            browser.click("#portfolio-strategy-accordion > summary")
            browser.wait_for(
                "Boolean(document.getElementById('portfolio-strategy-accordion')?.open)",
                desc="portfolio strategy accordion open",
            )
        browser.click("[data-save-portfolio-strategy]")
        strat_block = browser.eval_js(
            """(() => {
                const notice = document.getElementById("ui-notice-banner");
                return {
                    anyOpenDialog: Boolean(document.querySelector("dialog[open]")),
                    noticeHidden: Boolean(!notice || notice.hidden),
                    noticeIsError: Boolean(notice && notice.classList.contains("is-error")),
                };
            })()"""
        )
        assert strat_block["anyOpenDialog"] is False
        assert strat_block["noticeHidden"] is False and strat_block["noticeIsError"] is False

        browser.click('[data-portfolio-range="5y"]')
        browser.click('[data-portfolio-range="1y"]')
        browser.click("#portfolio-trade-history-accordion > summary")
        browser.wait_for(
            """(() => {
                const acc = document.getElementById("portfolio-trade-history-accordion");
                return Boolean(acc && acc.open && acc.querySelectorAll("tbody tr").length >= 1);
            })()""",
            desc="Bridge Brokerage trade history loaded",
        )
        browser.assert_no_horizontal_overflow("portfolios tab")
        browser.assert_clean("portfolios tab")

        # 5. `Projections`: test basis, goal, haircut overrides, R2/R4 What-If static-demo honesty & 1-click solve_age,
        #    R3/R4 Sequence Shock coupling, and CSV export
        browser.navigate_tab("projections")
        browser.set_value('select[data-action="change-retirement-basis"]', "classic_60_40")
        browser.set_value('select[data-action="change-optimization-goal"]', "self")
        browser.set_value('select[data-action="change-haircut"]', "-1%")
        if browser.eval_js("Boolean(document.getElementById('btn-proj-override-reset'))"):
            browser.click("#btn-proj-override-reset")

        # Gate 3 (part A): 1-click `[data-action="whatif-test-retirement-age"]` -> `solve_age` 4-card delta strip
        assert browser.eval_js(
            "Boolean(document.querySelector('[data-action=\"whatif-test-retirement-age\"]'))"
        ) is True, "Expected [data-action='whatif-test-retirement-age'] unconditionally rendered on demo_data"
        browser.click('[data-action="whatif-test-retirement-age"]')
        browser.wait_for(
            "Boolean(document.getElementById('what-if-delta-strip') && window.WC.state.whatIfResult?.what_if)",
            desc="1-click whatif-test-retirement-age opened drawer and rendered solve_age delta strip",
        )
        solve_age_state = browser.eval_js(
            """(() => ({
                drawerHidden: Boolean(document.getElementById("what-if-drawer")?.hidden),
                modeVal: document.getElementById("whatif-planning-mode")?.value || "",
                cardCount: document.querySelectorAll("#what-if-delta-strip .what-if-delta-card").length,
            }))()"""
        )
        assert solve_age_state["drawerHidden"] is False
        assert solve_age_state["modeVal"] == "solve_age"
        assert solve_age_state["cardCount"] == 4, (
            f"Expected 4-card comparison strip on solve_age preview, got {solve_age_state}"
        )

        # Gate 3 (part B): Static demo What-If read-only honesty + blocked custom-lever `#what-if-error`
        whatif_lock_info = browser.eval_js(
            """(() => {
                const note = document.getElementById("what-if-static-demo-note");
                const modeSel = document.getElementById("whatif-planning-mode");
                const runBtn = document.getElementById("btn-run-what-if");
                const resetBtn = document.getElementById("btn-what-if-reset");
                const saveBtn = document.getElementById("btn-what-if-save-datafile");
                const applyBtn = document.getElementById("btn-what-if-apply");
                const customIds = [
                    "whatif-annual-spend",
                    "whatif-net-income",
                    "whatif-ret-age",
                    "whatif-spouse-ret-age",
                    "whatif-swr",
                    "whatif-ss-age",
                    "whatif-spouse-ss-age",
                    "whatif-plan-end-age",
                    "whatif-spouse-plan-end-age",
                    "whatif-event-amount",
                    "whatif-event-year",
                    "whatif-event-name",
                ];
                const customStates = customIds
                    .map((id) => {
                        const el = document.getElementById(id);
                        if (!el) return null;
                        const wrap = el.closest(".form-field, .what-if-mode-swr-inline");
                        return {
                            id,
                            disabled: Boolean(el.disabled),
                            inactiveWrap: Boolean(wrap && wrap.classList.contains("is-mode-inactive")),
                        };
                    })
                    .filter(Boolean);
                return {
                    noteVisible: Boolean(note && !note.hidden && note.classList.contains("cashflow-provenance-banner")),
                    noteText: note ? note.textContent.replace(/\\s+/g, " ").trim() : "",
                    modeEnabled: Boolean(modeSel && !modeSel.disabled),
                    runEnabled: Boolean(runBtn && !runBtn.disabled),
                    resetEnabled: Boolean(resetBtn && !resetBtn.disabled),
                    saveDisabled: Boolean(saveBtn && saveBtn.disabled),
                    applyDisabled: Boolean(applyBtn && applyBtn.disabled),
                    customStates,
                };
            })()"""
        )
        assert whatif_lock_info["noteVisible"] is True
        assert "planning mode" in whatif_lock_info["noteText"].lower()
        assert whatif_lock_info["modeEnabled"] is True
        assert whatif_lock_info["runEnabled"] is True
        assert whatif_lock_info["resetEnabled"] is True
        assert whatif_lock_info["saveDisabled"] is True
        assert whatif_lock_info["applyDisabled"] is True
        assert len(whatif_lock_info["customStates"]) >= 4
        for c_state in whatif_lock_info["customStates"]:
            assert c_state["disabled"] is True and c_state["inactiveWrap"] is True, (
                f"Expected What-If custom input disabled with .is-mode-inactive: {c_state}"
            )

        browser.set_value("#whatif-planning-mode", "fixed_both")
        browser.wait_for(
            "document.getElementById('whatif-planning-mode')?.value === 'fixed_both'",
            desc="What-If mode switched to fixed_both",
        )
        # Simulate a custom-lever override payload being submitted in static demo -> must surface #what-if-error
        browser.eval_js(
            """(() => {
                const inp = document.getElementById("whatif-ret-age");
                if (inp) inp.value = "58";
                return Boolean(inp);
            })()"""
        )
        browser.click("#btn-run-what-if")
        whatif_custom_block = browser.eval_js(
            """(() => {
                const errEl = document.getElementById("what-if-error");
                const notice = document.getElementById("ui-notice-banner");
                return {
                    whatIfErrorHidden: Boolean(!errEl || errEl.hidden),
                    whatIfErrorText: errEl ? errEl.textContent.trim() : "",
                    anyOpenDialog: Boolean(document.querySelector("dialog[open]")),
                    noticeHidden: Boolean(!notice || notice.hidden),
                    noticeIsError: Boolean(notice && notice.classList.contains("is-error")),
                };
            })()"""
        )
        assert whatif_custom_block["whatIfErrorHidden"] is False, (
            f"Blocked custom-lever What-If must reveal #what-if-error: {whatif_custom_block}"
        )
        assert "local ebenezer money app" in whatif_custom_block["whatIfErrorText"].lower()
        assert whatif_custom_block["anyOpenDialog"] is False
        assert whatif_custom_block["noticeHidden"] is False and whatif_custom_block["noticeIsError"] is False
        browser.click("#btn-what-if-reset")
        browser.click("#btn-toggle-what-if-drawer")

        # Gate 4 (demo_data): Sequence Shock (`#sorr-shock-select`) toolbar-to-scorecard coupling
        _assert_sorr_scorecard_coupling(browser, "demo_data")

        browser.click("#projections-schedule-accordion > summary")
        browser.wait_for(
            "Boolean(document.getElementById('projections-schedule-accordion')?.open)",
            desc="projections schedule accordion open",
        )
        browser.click("#btn-export-projections-csv")
        browser.assert_no_horizontal_overflow("projections tab")
        browser.assert_clean("projections tab")

        # 5b. `Reports`: verify read-only static-demo notice renders with zero /api/reports fetches or errors
        browser.navigate_tab("reports")
        reports_info = browser.eval_js(
            """(() => {
                const panel = document.getElementById("reports-panel");
                const noticeCard = document.getElementById("reports-static-notice");
                return {
                    hidden: Boolean(!panel || panel.hidden),
                    hasNoticeCard: Boolean(noticeCard),
                    text: panel ? panel.textContent.replace(/\\s+/g, " ").trim() : "",
                };
            })()"""
        )
        assert reports_info["hidden"] is False
        assert reports_info["hasNoticeCard"] is True
        assert "local ebenezer money server" in reports_info["text"].lower()
        browser.assert_no_horizontal_overflow("reports tab")
        browser.assert_clean("reports tab")

        # 6. `Guides`: open first guide card and verify Markdown + Plotly chart mount
        browser.navigate_tab("guides")
        browser.wait_for(
            "document.querySelectorAll('#guides-panel [data-open-guide]').length >= 5",
            desc="guides catalog cards rendered",
        )
        browser.click("#guides-panel [data-open-guide]")
        browser.wait_for(
            """(() => {
                const panel = document.getElementById("guides-panel");
                return Boolean(panel && panel.querySelector("svg.main-svg"));
            })()""",
            timeout_s=15.0,
            desc="guide reader markdown and Plotly SVG mounted",
        )
        opened_guide_hash = browser.eval_js("window.location.hash")
        assert opened_guide_hash.startswith("#guides/"), f"Expected #guides/<slug>, got {opened_guide_hash}"
        sticky_demo = browser.eval_js(
            """(async () => {
                window.scrollTo(0, 800);
                await new Promise((r) => setTimeout(r, 120));
                const appBar = document.querySelector(".app-bar");
                const tb = document.querySelector("#guides-panel .guide-reader-toolbar");
                const back = document.getElementById("btn-back-to-guides");
                const abR = appBar?.getBoundingClientRect();
                const tbR = tb?.getBoundingClientRect();
                const bR = back?.getBoundingClientRect();
                const hit = bR ? document.elementFromPoint(Math.round(bR.left + bR.width / 2), Math.round(bR.top + bR.height / 2)) : null;
                window.scrollTo(0, 0);
                return {
                  abBottom: abR ? Math.round(abR.bottom) : null,
                  tbTop: tbR ? Math.round(tbR.top) : null,
                  tbHeight: tbR ? Math.round(tbR.height) : null,
                  backClickable: Boolean(hit && back && (hit === back || back.contains(hit))),
                };
            })()""",
            await_promise=True,
        )
        assert sticky_demo["abBottom"] - 2 <= sticky_demo["tbTop"] <= sticky_demo["abBottom"] + 4, (
            f"Static demo sticky guide toolbar misaligned under .app-bar + banner: {sticky_demo}"
        )
        assert 28 <= sticky_demo["tbHeight"] <= 64, f"Static demo sticky toolbar too tall: {sticky_demo}"
        assert sticky_demo["backClickable"] is True, f"Static demo #btn-back-to-guides occluded: {sticky_demo}"

        browser.eval_js("window.history.back(); true;")
        browser.wait_for(
            "window.location.hash === '#guides' && Boolean(document.getElementById('guides-search-input'))",
            timeout_s=10.0,
            desc="static demo Browser Back returned to #guides catalog",
        )
        browser.goto(f"{base_url}/demo/{opened_guide_hash}")
        browser.wait_for(
            "Boolean(document.querySelector('#guides-panel [data-guide-reader]') && document.querySelector('#guides-panel svg.main-svg'))",
            timeout_s=15.0,
            desc="static demo direct cold load to #guides/<slug>",
        )
        browser.assert_no_horizontal_overflow("guides reader")
        browser.assert_clean("guides reader")

        # 7. `Settings`: Gate 1 (control allowlist sweep), Gate 2 (zero autosave claims),
        #    hydrated profile & network cards, backup/CSV exports, and read-only lock checks
        browser.navigate_tab("settings")
        settings_audit = browser.eval_js(
            """(() => {
                const extras = document.getElementById("settings-extras");
                const badge = document.getElementById("profile-save-status");
                const banner = document.getElementById("settings-static-demo-banner");
                const bannerRect = banner ? banner.getBoundingClientRect() : null;
                const lockedRoots = [
                    "profile-settings-card",
                    "spending-categories-settings-card",
                    "external-sources-settings-card",
                ];
                const unexpectedEnabled = [];
                const unexpectedDisabled = [];
                for (const rootId of lockedRoots) {
                    const root = document.getElementById(rootId);
                    if (!root) continue;
                    root.querySelectorAll("input, select, textarea, button").forEach((el) => {
                        const allowlisted = el.id === "prof-dollars-mode" || el.classList.contains("info-popover-btn");
                        if (allowlisted) {
                            if (el.disabled) unexpectedDisabled.push(el.id || el.tagName);
                        } else if (!el.disabled) {
                            unexpectedEnabled.push(el.id || el.name || el.tagName);
                        }
                    });
                }
                const allowlistedStates = [
                    "prof-dollars-mode",
                    "settings-datafile-select",
                    "btn-export-backup-json",
                    "btn-settings-export-transactions-csv",
                    "btn-settings-export-holdings-csv",
                    "btn-copy-exit-converter-prompt",
                    "btn-data-portability-info",
                ].map((id) => {
                    const el = document.getElementById(id);
                    return { id, present: Boolean(el), disabled: el ? Boolean(el.disabled) : null };
                });
                const p1Name = document.getElementById("prof-p1-name");
                const catTier = document.querySelector(
                    "#spending-categories-settings-card tr[data-settings-cat-row] select[data-settings-cat-tier]"
                );
                const refreshBtn = document.getElementById("btn-refresh-now");
                return {
                    p1Val: p1Name ? p1Name.value : "",
                    p1Disabled: Boolean(p1Name && p1Name.disabled),
                    p1InactiveWrap: Boolean(p1Name?.closest(".form-field")?.classList.contains("is-mode-inactive")),
                    catTierDisabled: Boolean(catTier && catTier.disabled),
                    refreshDisabled: Boolean(refreshBtn && refreshBtn.disabled),
                    extrasText: extras ? extras.textContent.replace(/\\s+/g, " ").trim() : "",
                    badgeClass: badge ? badge.className : "",
                    badgeText: badge ? badge.textContent.trim() : "",
                    bannerVisible: Boolean(
                        banner &&
                        !banner.hidden &&
                        getComputedStyle(banner).display !== "none" &&
                        bannerRect &&
                        bannerRect.height > 0
                    ),
                    unexpectedEnabled,
                    unexpectedDisabled,
                    allowlistedStates,
                };
            })()"""
        )
        assert settings_audit["p1Val"] != ""
        assert "127.0.0.1" in settings_audit["extrasText"]
        assert settings_audit["badgeClass"] == "badge-muted"
        assert settings_audit["badgeText"] == "Read-only in demo"
        assert settings_audit["bannerVisible"] is True
        assert "changes save automatically" not in settings_audit["extrasText"].lower()
        assert "saved automatically" not in settings_audit["extrasText"].lower()
        assert settings_audit["unexpectedEnabled"] == [], (
            f"Expected all non-allowlisted controls disabled in Settings demo: {settings_audit['unexpectedEnabled']}"
        )
        assert settings_audit["unexpectedDisabled"] == [], (
            f"Expected allowlisted Settings controls enabled in demo: {settings_audit['unexpectedDisabled']}"
        )
        assert settings_audit["p1Disabled"] is True and settings_audit["p1InactiveWrap"] is True
        assert settings_audit["catTierDisabled"] is True
        assert settings_audit["refreshDisabled"] is True
        for st_item in settings_audit["allowlistedStates"]:
            assert st_item["present"] is True and st_item["disabled"] is False, (
                f"Expected allowlisted Settings/portability control interactive: {st_item}"
            )

        browser.click("#btn-export-backup-json")
        browser.click("#btn-settings-export-transactions-csv")
        browser.click("#btn-settings-export-holdings-csv")
        browser.click("#btn-data-portability-info")
        assert browser.eval_js(
            "Boolean(document.getElementById('data-portability-popover')?.matches(':popover-open'))"
        ) is True
        browser.click("#btn-copy-exit-converter-prompt")
        browser.press_key("Escape", code="Escape", key_code=27)

        browser.click("#lbl-datafile-db-import")
        assert "read-only" in browser.eval_js(
            "document.getElementById('ui-notice-banner')?.textContent || ''"
        ).lower()

        # `#prof-dollars-mode` updates in-memory without reverting or erroring inside `<summary>` accordion
        if not browser.eval_js("Boolean(document.getElementById('settings-advanced-assumptions-panel')?.open)"):
            browser.click("#settings-advanced-assumptions-panel > summary")
            browser.wait_for(
                "Boolean(document.getElementById('settings-advanced-assumptions-panel')?.open)",
                desc="settings advanced assumptions panel open",
            )
        browser.set_value("#prof-dollars-mode", "nominal")
        dollars_mode_state = browser.eval_js(
            """(() => ({
                domVal: document.getElementById("prof-dollars-mode")?.value || "",
                stateVal: window.WC?.state?.payload?.user_profile?.projection_dollars_mode || "",
                dirtyRows: Boolean(window.WC?.ui?.hasDirtySettingsCategoryRows?.()),
                catErrHidden: Boolean(!document.getElementById("settings-categories-error") || document.getElementById("settings-categories-error").hidden),
            }))()"""
        )
        assert dollars_mode_state["domVal"] == "nominal"
        assert dollars_mode_state["stateVal"] == "nominal"
        assert dollars_mode_state["dirtyRows"] is False
        assert dollars_mode_state["catErrHidden"] is True
        browser.set_value("#prof-dollars-mode", "real")
        browser.assert_no_horizontal_overflow("settings tab")
        browser.assert_clean("settings tab")

        browser.navigate_tab("overview")
        assert browser.eval_js("window.WC.getActiveTab()") == "overview"

        # 8. Check 375x812 and 1000x900 across Accounts, Portfolios, Projections, Settings, and Legal hashes
        for legal_slug in ("about", "privacy", "terms", "disclaimer"):
            for vp in (MOBILE_VIEWPORT, DESKTOP_VIEWPORT):
                browser.set_viewport(vp)
                browser.goto(f"/demo/#{legal_slug}", wait_ready=False, dismiss_onboarding=False)
                browser.wait_for(
                    """(() => {
                        const lp = document.getElementById("legal-panel");
                        return Boolean(lp && !lp.hidden && lp.textContent.trim().length > 80);
                    })()""",
                    desc=f"legal panel #{legal_slug} visible",
                )
                browser.assert_no_horizontal_overflow(f"legal #{legal_slug} {vp.width}x{vp.height}")
                browser.assert_clean(f"legal #{legal_slug} {vp.width}x{vp.height}")

        csp_violations = browser.eval_js("window.__wcCspViolations || []")
        assert csp_violations == [], f"CSP violations on SPA: {csp_violations}"

        spa_tx_fetches = sum(
            1 for (_, path, _) in req_log if path.split("?", 1)[0] == "/api/transactions.json"
        )
        assert spa_tx_fetches == 1, (
            f"Expected /api/transactions.json cached after 1 GET across SPA session, got {spa_tx_fetches}"
        )

        # 9. Live 6-scenario household switcher in App Bar, Gate 4 (early_retiree_aca_bridge SORR),
        #    Gate 5 ($1-exact spending popover parity across desktop & mobile), + standalone static pages
        browser.set_viewport(DESKTOP_VIEWPORT)
        browser.goto("/demo/", wait_ready=True, dismiss_onboarding=False)
        df_option_count = browser.eval_js(
            "document.querySelectorAll('#app-bar-datafile-select option').length"
        )
        assert df_option_count == 6, f"Expected 6 showcase scenarios in App Bar selector, got {df_option_count}"
        _assert_spending_popovers_parity(browser, "demo_data")

        browser.set_viewport(DESKTOP_VIEWPORT)
        browser.set_value("#app-bar-datafile-select", "early_retiree_aca_bridge")
        browser.wait_for(
            "window.WC?.state?.payload?.datafiles?.active_slug === 'early_retiree_aca_bridge'",
            timeout_s=10.0,
            desc="switched to early_retiree_aca_bridge scenario",
        )
        browser.navigate_tab("projections")
        _assert_sorr_scorecard_coupling(browser, "early_retiree_aca_bridge")
        _assert_spending_popovers_parity(browser, "early_retiree_aca_bridge")
        browser.assert_no_horizontal_overflow("early_retiree_aca_bridge projections")
        browser.assert_clean("early_retiree_aca_bridge projections")

        browser.set_viewport(DESKTOP_VIEWPORT)
        browser.set_value("#app-bar-datafile-select", "demo_data")
        browser.wait_for(
            "window.WC?.state?.payload?.datafiles?.active_slug === 'demo_data'",
            timeout_s=10.0,
            desc="switched back to demo_data scenario",
        )

        # Standalone static pages across 375x812 and 1440x960
        for static_path in (
            "/",
            "/self-hosted/",
            "/compare/",
            "/retirement-tax-planner/",
            "/guides/",
            "/architecture/",
            "/about/",
            "/privacy/",
            "/terms/",
            "/disclaimer/",
            "/404.html",
        ):
            for vp in (MOBILE_VIEWPORT, DESKTOP_VIEWPORT):
                browser.set_viewport(vp)
                browser.goto(static_path, wait_ready=False, dismiss_onboarding=False)
                browser.wait_for(
                    "document.readyState === 'complete' && Boolean(document.querySelector('.static-doc-shell'))",
                    desc=f"{static_path} loaded",
                )
                if static_path == "/":
                    home_layout = browser.eval_js(
                        """(() => {
                            const hero = document.getElementById("hero");
                            const previews = document.getElementById("app-previews");
                            const stats = document.getElementById("stats-strip");
                            const navLinks = Array.from(document.querySelectorAll(".static-doc-nav a"));
                            const navCenters = navLinks.map((a) => {
                                const r = a.getBoundingClientRect();
                                return Math.round(r.top + r.height / 2);
                            });
                            const statTops = Array.from(document.querySelectorAll("#stats-strip .static-doc-stat-card")).map(
                                (c) => Math.round(c.getBoundingClientRect().top)
                            );
                            const uniqueRows = (vals) => {
                                const rows = [];
                                for (const v of vals) {
                                    if (!rows.some((r) => Math.abs(r - v) <= 6)) rows.push(v);
                                }
                                return rows.length;
                            };
                            const previewCards = previews
                                ? Array.from(previews.querySelectorAll("a.static-hero-preview-link"))
                                : [];
                            const previewRects = previewCards.map((el) => el.getBoundingClientRect());
                            const heroRect = hero ? hero.getBoundingClientRect() : null;
                            return {
                                heroBottom: heroRect ? heroRect.bottom : -1,
                                heroWidth: heroRect ? heroRect.width : -1,
                                heroImgCount: hero ? hero.querySelectorAll("img").length : -1,
                                previewsTop: previews ? previews.getBoundingClientRect().top : -1,
                                previewsBottom: previews ? previews.getBoundingClientRect().bottom : -1,
                                previewCount: previewCards.length,
                                primaryWidth: previewRects[0] ? previewRects[0].width : -1,
                                primaryBottom: previewRects[0] ? previewRects[0].bottom : -1,
                                secondTop: previewRects[1] ? previewRects[1].top : -1,
                                thirdTop: previewRects[2] ? previewRects[2].top : -1,
                                previewRowCount: uniqueRows(previewRects.map((r) => Math.round(r.top))),
                                statsTop: stats ? stats.getBoundingClientRect().top : -1,
                                navLinkCount: navLinks.length,
                                navRowCount: uniqueRows(navCenters),
                                statRowCount: uniqueRows(statTops),
                            };
                        })()"""
                    )
                    assert home_layout["navLinkCount"] == 7
                    assert home_layout["heroImgCount"] == 0
                    assert home_layout["previewCount"] == 3
                    assert abs(home_layout["primaryWidth"] - home_layout["heroWidth"]) <= 1
                    assert home_layout["heroBottom"] <= home_layout["previewsTop"] + 1
                    assert home_layout["previewsBottom"] <= home_layout["statsTop"] + 1
                    if vp == DESKTOP_VIEWPORT:
                        assert home_layout["navRowCount"] == 1, (
                            f"Expected single-row desktop nav on /, got {home_layout}"
                        )
                        assert home_layout["previewRowCount"] == 2, (
                            f"Expected 1 full-width + 2 side-by-side desktop screenshots on /, got {home_layout}"
                        )
                        assert home_layout["primaryBottom"] <= home_layout["secondTop"] + 1
                        assert abs(home_layout["secondTop"] - home_layout["thirdTop"]) <= 2
                        assert home_layout["statRowCount"] == 1, (
                            f"Expected 4x1 desktop #stats-strip on /, got {home_layout}"
                        )
                    else:
                        assert home_layout["previewRowCount"] == 3, (
                            f"Expected 3 stacked mobile screenshots on /, got {home_layout}"
                        )
                        assert home_layout["statRowCount"] == 2, (
                            f"Expected compact 2x2 mobile #stats-strip on /, got {home_layout}"
                        )
                doc_sticky_info = browser.eval_js(
                    """(() => {
                        const hdr = document.querySelector(".static-doc-header");
                        const banner = document.getElementById("static-demo-banner");
                        const hr = hdr ? hdr.getBoundingClientRect() : null;
                        const br = banner ? banner.getBoundingClientRect() : null;
                        return {
                            headerPosition: hdr ? getComputedStyle(hdr).position : "",
                            headerTop: hr ? hr.top : -1,
                            bannerPresent: Boolean(banner),
                            bannerHidden: Boolean(!banner || banner.hidden),
                            bannerHeight: br ? br.height : 0,
                            bannerBottom: br ? br.bottom : -1,
                            bannerText: banner ? banner.textContent.replace(/\\s+/g, " ").trim() : "",
                        };
                    })()"""
                )
                assert doc_sticky_info["headerPosition"] == "sticky"
                if static_path in ("/", "/404.html"):
                    assert doc_sticky_info["bannerPresent"] is False, (
                        f"{static_path} should not render #static-demo-banner: {doc_sticky_info}"
                    )
                else:
                    assert doc_sticky_info["bannerHidden"] is False and doc_sticky_info["bannerHeight"] > 0
                    assert doc_sticky_info["bannerBottom"] <= doc_sticky_info["headerTop"] + 1, (
                        f"Expected #static-demo-banner above .static-doc-header on {static_path}: {doc_sticky_info}"
                    )
                    assert REQUIRED_BANNER_TEXT in doc_sticky_info["bannerText"]
                browser.assert_no_horizontal_overflow(f"{static_path} {vp.width}x{vp.height}")
                browser.assert_clean(f"{static_path} {vp.width}x{vp.height}")

        # Verify direct deep link `/demo/?scenario=early_retiree_aca_bridge#projections` cold-boots cleanly
        browser.set_viewport(DESKTOP_VIEWPORT)
        browser.goto("/demo/?scenario=early_retiree_aca_bridge#projections", wait_ready=True, dismiss_onboarding=False)
        browser.wait_for(
            "window.WC?.state?.payload?.datafiles?.active_slug === 'early_retiree_aca_bridge'",
            timeout_s=10.0,
            desc="cold boot direct scenario deep link",
        )
        browser.assert_no_horizontal_overflow("cold boot scenario deep link")
        browser.assert_clean("cold boot scenario deep link")

        # Verify standalone static guide article renders full prose and interactive charts cleanly
        for guide_slug in (
            "hope-is-not-a-strategy-retirement-takes-planning",
            "why-spreadsheets-fail-at-roth-conversions",
        ):
            for vp in (MOBILE_VIEWPORT, DESKTOP_VIEWPORT):
                browser.set_viewport(vp)
                browser.goto(
                    f"/guides/{guide_slug}/",
                    wait_ready=False,
                    dismiss_onboarding=False,
                )
                browser.wait_for(
                    "document.readyState === 'complete' && document.querySelectorAll('#guide-article svg.main-svg').length > 0",
                    timeout_s=15.0,
                    desc=f"standalone static guide {guide_slug} charts rendered at {vp.width}x{vp.height}",
                )
                browser.assert_no_horizontal_overflow(
                    f"standalone static guide {guide_slug} {vp.width}x{vp.height}"
                )
                browser.assert_clean(
                    f"standalone static guide {guide_slug} {vp.width}x{vp.height}"
                )

        # Clicking the Bellman DP guide link on / navigates cleanly to /guides/why-spreadsheets-fail-at-roth-conversions/
        browser.set_viewport(DESKTOP_VIEWPORT)
        browser.goto("/", wait_ready=False, dismiss_onboarding=False)
        browser.wait_for(
            "document.readyState === 'complete' && Boolean(document.querySelector('#dp-spotlight a[href=\"/guides/why-spreadsheets-fail-at-roth-conversions/\"]'))",
            desc="home page Bellman DP spotlight link visible",
        )
        browser.click('#dp-spotlight a[href="/guides/why-spreadsheets-fail-at-roth-conversions/"]')
        browser.wait_for(
            "window.location.pathname === '/guides/why-spreadsheets-fail-at-roth-conversions/' && document.querySelectorAll('#guide-article svg.main-svg').length > 0",
            timeout_s=15.0,
            desc="Bellman DP spotlight navigated cleanly to guide with Plotly charts",
        )
        browser.assert_no_horizontal_overflow("home -> bellman dp guide")
        browser.assert_clean("home -> bellman dp guide")

        browser.click('.static-doc-nav a[href="/demo/"]')
        browser.wait_for(
            "document.readyState === 'complete' && Boolean(window.WC && window.WC.isStaticDemo())",
            desc="navigated back to live demo /demo/",
        )
        browser.wait_idle()
        assert browser.eval_js("Boolean(document.getElementById('overview-community-callout'))") is False, (
            "Static demo /demo/ must never render #overview-community-callout"
        )
        browser.assert_no_horizontal_overflow("return from guide to /demo/")
        browser.assert_clean("return from guide to /demo/")

        # Clicking the top-left brand logo on /demo/ returns to home page / with GitHub CTA and zero waitlist modal
        browser.click('.app-bar a.brand-home-link[href="/"]')
        browser.wait_for(
            "document.readyState === 'complete' && window.location.pathname === '/' && Boolean(document.getElementById('hero'))",
            desc="top-left logo on /demo/ navigated to /",
        )
        home_cta_state = browser.eval_js(
            f"""(() => ({{
                hasGithubCta: Boolean(document.querySelector('#hero a[href="{GITHUB_REPO_URL}"]')),
                hasGetStarted: Boolean(document.getElementById("get-started")),
                hasPausedDialog: Boolean(document.getElementById("eb-checkout-paused-dialog")),
            }}))()"""
        )
        assert home_cta_state == {
            "hasGithubCta": True,
            "hasGetStarted": True,
            "hasPausedDialog": False,
        }
        browser.assert_no_horizontal_overflow("logo click /demo/ -> /")
        browser.assert_clean("logo click /demo/ -> /")

        # 10. Static HTTP server request log assertions: zero 4xx/5xx and zero non-GET/HEAD requests!
        assert len(req_log) >= 20
        bad_statuses = [(m, p, c) for (m, p, c) in req_log if c >= 400]
        non_get_methods = [(m, p, c) for (m, p, c) in req_log if m not in ("GET", "HEAD")]
        assert bad_statuses == [], f"Unexpected HTTP 4xx/5xx responses on static server: {bad_statuses}"
        assert non_get_methods == [], f"Unexpected non-GET/HEAD requests on static server: {non_get_methods}"
        fetched_paths: Dict[str, int] = {}
        for _, path, _ in req_log:
            clean_p = path.split("?", 1)[0]
            fetched_paths[clean_p] = fetched_paths.get(clean_p, 0) + 1
        assert fetched_paths.get("/api/transactions.json", 0) <= 2, (
            f"Expected <= 2 /api/transactions.json GETs including return navigation, got counts={fetched_paths}"
        )
    finally:
        browser.close()
