"""
Milestone 3 UI tests for conditional Flexible Spending Guardrails controls in Settings.

Covers:
1. `(±15%)` removal from `#prof-spending-policy` and plain-language markup/accessibility.
2. Conditional visibility of `#prof-guardrails-fields-wrap` (`fixed` vs `dynamic`).
3. Defaults (`50`, `5.0`, `2.5`, `90`), `0` preservation (`??`), silent auto-save (`change`/`focusout`),
   reload persistence, visible bounds & empty validation (`failField`), hidden-draft safety when
   switching back to `fixed`, and deferred dashboard recalculation on leaving Settings.
"""

from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Dict, List

from fastapi.testclient import TestClient
import pytest

from ebenezer.config import build_frontend_defaults_payload
from tests._gui_dom_harness import (
    _run_node_gui_scenario,
    live_gui_server,
)

__all__ = ["live_gui_server"]

FORBIDDEN_UI_JARGON_RE = re.compile(
    r"\b(telemetry|lumpy|statutory|decumulation|waterfall|capex)\b",
    re.IGNORECASE,
)


class _GuardrailsMarkupParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_profile_form = False
        self.profile_form_depth = 0
        self.in_guardrails_wrap = False
        self.guardrails_wrap_depth = 0
        self.in_spending_select = False
        self.in_option = False
        self.in_label_for: str | None = None
        self.in_hint_id: str | None = None

        self.profile_form_text: List[str] = []
        self.profile_form_ids: set[str] = set()
        self.profile_form_title_attrs: List[str] = []
        self.spending_policy_attrs: Dict[str, str | None] = {}
        self.spending_options: List[Dict[str, str]] = []
        self._curr_option_val = ""
        self._curr_option_text: List[str] = []

        self.guardrails_wrap_attrs: Dict[str, str | None] = {}
        self.guardrail_inputs: Dict[str, Dict[str, str | None]] = {}
        self.labels_by_for: Dict[str, str] = {}
        self.hints_by_id: Dict[str, str] = {}
        self._curr_label_text: List[str] = []
        self._curr_hint_text: List[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        el_id = attr_map.get("id") or ""

        if tag == "form" and el_id == "profile-form":
            self.in_profile_form = True
            self.profile_form_depth = 1
        elif self.in_profile_form and tag == "form":
            self.profile_form_depth += 1

        if self.in_profile_form:
            if el_id:
                self.profile_form_ids.add(el_id)
            if "title" in attr_map:
                self.profile_form_title_attrs.append(el_id or tag)

        if tag == "select" and el_id == "prof-spending-policy":
            self.in_spending_select = True
            self.spending_policy_attrs = attr_map

        if self.in_spending_select and tag == "option":
            self.in_option = True
            self._curr_option_val = attr_map.get("value") or ""
            self._curr_option_text = []

        if tag == "div" and el_id == "prof-guardrails-fields-wrap":
            self.in_guardrails_wrap = True
            self.guardrails_wrap_depth = 1
            self.guardrails_wrap_attrs = attr_map
        elif self.in_guardrails_wrap and tag == "div":
            self.guardrails_wrap_depth += 1

        if self.in_guardrails_wrap and tag == "input":
            self.guardrail_inputs[el_id] = attr_map

        if self.in_profile_form and tag == "label" and attr_map.get("for"):
            self.in_label_for = attr_map["for"]
            self._curr_label_text = []

        if self.in_profile_form and el_id.endswith("-hint"):
            self.in_hint_id = el_id
            self._curr_hint_text = []

    def handle_endtag(self, tag: str) -> None:
        if self.in_option and tag == "option":
            self.spending_options.append(
                {
                    "value": self._curr_option_val,
                    "text": "".join(self._curr_option_text).strip(),
                }
            )
            self.in_option = False

        if self.in_spending_select and tag == "select":
            self.in_spending_select = False

        if self.in_label_for and tag == "label":
            self.labels_by_for[self.in_label_for] = "".join(self._curr_label_text).strip()
            self.in_label_for = None

        if self.in_hint_id and tag == "span":
            self.hints_by_id[self.in_hint_id] = "".join(self._curr_hint_text).strip()
            self.in_hint_id = None

        if self.in_guardrails_wrap and tag == "div":
            self.guardrails_wrap_depth -= 1
            if self.guardrails_wrap_depth <= 0:
                self.in_guardrails_wrap = False

        if self.in_profile_form and tag == "form":
            self.profile_form_depth -= 1
            if self.profile_form_depth <= 0:
                self.in_profile_form = False

    def handle_data(self, data: str) -> None:
        if self.in_profile_form:
            self.profile_form_text.append(data)
        if self.in_option:
            self._curr_option_text.append(data)
        if self.in_label_for:
            self._curr_label_text.append(data)
        if self.in_hint_id:
            self._curr_hint_text.append(data)


def test_settings_guardrails_markup_and_no_hardcoded_15pct_label(api_client: TestClient):
    resp = api_client.get("/")
    assert resp.status_code == 200
    html = resp.text

    parser = _GuardrailsMarkupParser()
    parser.feed(html)

    # Zero manual save/reset buttons and zero (±15%) label
    assert "btn-save-profile" not in parser.profile_form_ids
    assert "btn-reset-profile-form" not in parser.profile_form_ids
    assert "profile-sticky-save-bar" not in parser.profile_form_ids
    assert "±15%" not in html
    assert "(±15%)" not in html

    # Zero title= attributes and zero forbidden jargon inside #profile-form
    assert parser.profile_form_title_attrs == []
    profile_text = " ".join(parser.profile_form_text)
    assert FORBIDDEN_UI_JARGON_RE.search(profile_text) is None

    # Spending policy dropdown options & aria-describedby hint
    assert parser.spending_options == [
        {"value": "fixed", "text": "Fixed real spending"},
        {"value": "dynamic", "text": "Flexible spending guardrails"},
    ]
    sp_hint_id = parser.spending_policy_attrs.get("aria-describedby")
    assert sp_hint_id == "prof-spending-policy-hint"
    assert parser.hints_by_id.get("prof-spending-policy-hint")

    # Constant #prof-guardrails-fields-wrap container (never hidden; disabled in place when fixed)
    wrap_classes = (parser.guardrails_wrap_attrs.get("class") or "").split()
    assert "form-grid" in wrap_classes
    assert "guardrails-fields-wrap" in wrap_classes
    assert "hidden" not in parser.guardrails_wrap_attrs

    expected_inputs = {
        "prof-swr-adjustment": {
            "name": "swr_adjustment",
            "data_bound": "swr_adjustment",
            "min": "0",
            "max": "200",
            "value": "50",
            "label": "Return sharing (%)",
        },
        "prof-change-cap-upper": {
            "name": "change_cap_upper",
            "data_bound": "change_cap",
            "min": "0",
            "max": "50",
            "value": "5.0",
            "label": "Max annual increase (%)",
        },
        "prof-change-cap-lower": {
            "name": "change_cap_lower",
            "data_bound": "change_cap",
            "min": "0",
            "max": "50",
            "value": "2.5",
            "label": "Max annual decrease (%)",
        },
        "prof-withdrawal-floor": {
            "name": "withdrawal_floor",
            "data_bound": "withdrawal_floor",
            "min": "0",
            "max": "100",
            "value": "90",
            "label": "Spending floor (% of baseline)",
        },
    }
    rt_controls = build_frontend_defaults_payload()["bounds"]["controls"]
    assert set(parser.guardrail_inputs.keys()) == set(expected_inputs.keys())
    for inp_id, exp in expected_inputs.items():
        attrs = parser.guardrail_inputs[inp_id]
        assert attrs.get("type") == "number"
        assert attrs.get("name") == exp["name"]
        assert attrs.get("step") == "any"
        assert attrs.get("inputmode") == "decimal"
        assert attrs.get("data-bound") == exp["data_bound"]
        assert "min" not in attrs
        assert "max" not in attrs
        assert rt_controls[exp["data_bound"]] == {
            "min": exp["min"],
            "max": exp["max"],
            "step": "any",
        }
        assert attrs.get("value") == exp["value"]
        assert "required" not in attrs
        assert "title" not in attrs
        assert parser.labels_by_for.get(inp_id) == exp["label"]
        hint_id = attrs.get("aria-describedby")
        assert hint_id == f"{inp_id}-hint"
        assert parser.hints_by_id.get(hint_id)


def test_settings_guardrails_visibility_defaults_zero_preservation_and_silent_autosave(
    live_gui_server: str, tmp_path: Path
):
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const assert = require("assert");
        const { doc } = await bootAppPage();
        await goTab(doc, "settings");

        const policySel = doc.getElementById("prof-spending-policy");
        const wrap = doc.getElementById("prof-guardrails-fields-wrap");
        const saveBadge = doc.getElementById("profile-save-status");
        const errBox = doc.getElementById("profile-form-error");

        const swrAdjInp = doc.getElementById("prof-swr-adjustment");
        const capUpInp = doc.getElementById("prof-change-cap-upper");
        const capLoInp = doc.getElementById("prof-change-cap-lower");
        const floorInp = doc.getElementById("prof-withdrawal-floor");

        // 1. Initial state (`fixed`): wrapper stays visible, inputs disabled in place
        const initProf = await (await appFetch("/api/profile")).json();
        assert.strictEqual(initProf.spending_policy, "fixed");
        assert.strictEqual(wrap.hidden, false, "Guardrails wrap must remain visible when spending_policy is fixed");
        assert.strictEqual(wrap.classList.contains("is-mode-inactive"), true);
        assert.strictEqual(swrAdjInp.disabled, true);
        assert.strictEqual(capUpInp.disabled, true);
        assert.strictEqual(capLoInp.disabled, true);
        assert.strictEqual(floorInp.disabled, true);
        assert.strictEqual(swrAdjInp.value, "50");
        assert.strictEqual(capUpInp.value, "5");
        assert.strictEqual(capLoInp.value, "2.5");
        assert.strictEqual(floorInp.value, "90");

        // 2. Toggle to `dynamic` via change -> wrap activates & auto-saves
        policySel.value = "dynamic";
        policySel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert.strictEqual(wrap.hidden, false, "Guardrails wrap must stay visible when spending_policy is dynamic");
        assert.strictEqual(wrap.classList.contains("is-mode-inactive"), false);
        assert.strictEqual(swrAdjInp.disabled, false);
        assert.strictEqual(saveBadge.textContent, "Saved · Projections update when you leave Settings");
        const dynProf = await (await appFetch("/api/profile")).json();
        assert.strictEqual(dynProf.spending_policy, "dynamic");

        // 3. Live `input` -> "Editing…" with zero mid-keystroke PATCHes
        let patchCalls = 0;
        let dashCalls = 0;
        fetchHook = async (urlStr, opts = {}) => {
          const method = String(opts.method || "GET").toUpperCase();
          if (urlStr.startsWith("/api/profile") && method === "PATCH") {
            patchCalls += 1;
          }
          if (urlStr.startsWith("/api/dashboard") && method === "GET") {
            dashCalls += 1;
          }
        };

        swrAdjInp.value = "120";
        swrAdjInp.dispatchEvent(new MiniEvent("input"));
        await doc.flush();
        assert.strictEqual(patchCalls, 0, "input event must not trigger PATCH");
        assert.strictEqual(saveBadge.textContent, "Editing…");

        // 4. Silent auto-save on `change` and `focusout`
        swrAdjInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert.strictEqual(patchCalls, 1);
        assert.strictEqual(saveBadge.textContent, "Saved · Projections update when you leave Settings");

        capUpInp.value = "12.5";
        capUpInp.dispatchEvent(new MiniEvent("input"));
        capUpInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        capLoInp.value = "6.0";
        capLoInp.dispatchEvent(new MiniEvent("input"));
        capLoInp.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        floorInp.value = "75";
        floorInp.dispatchEvent(new MiniEvent("input"));
        floorInp.dispatchEvent(new MiniEvent("focusout"));
        await doc.flush();

        assert.strictEqual(patchCalls, 4);
        assert.strictEqual(saveBadge.textContent, "Saved · Projections update when you leave Settings");
        const updatedProf = await (await appFetch("/api/profile")).json();
        assert.strictEqual(updatedProf.swr_adjustment, 120.0);
        assert.strictEqual(updatedProf.change_cap_upper, 12.5);
        assert.strictEqual(updatedProf.change_cap_lower, 6.0);
        assert.strictEqual(updatedProf.withdrawal_floor, 75.0);

        // 5. Reload persistence
        fetchHook = null;
        const page2 = await bootAppPage();
        await goTab(page2.doc, "settings");
        assert.strictEqual(page2.doc.getElementById("prof-guardrails-fields-wrap").hidden, false);
        assert.strictEqual(page2.doc.getElementById("prof-swr-adjustment").value, "120");
        assert.strictEqual(page2.doc.getElementById("prof-change-cap-upper").value, "12.5");
        assert.strictEqual(page2.doc.getElementById("prof-change-cap-lower").value, "6");
        assert.strictEqual(page2.doc.getElementById("prof-withdrawal-floor").value, "75");

        // 6. `0` preservation (`??` vs `||`) across save and reload
        const zeroIds = [
          "prof-swr-adjustment",
          "prof-change-cap-upper",
          "prof-change-cap-lower",
          "prof-withdrawal-floor",
        ];
        for (const id of zeroIds) {
          const el = page2.doc.getElementById(id);
          el.value = "0";
          el.dispatchEvent(new MiniEvent("input"));
          el.dispatchEvent(new MiniEvent("change"));
          await page2.doc.flush();
        }
        const zeroProf = await (await appFetch("/api/profile")).json();
        assert.strictEqual(zeroProf.swr_adjustment, 0.0);
        assert.strictEqual(zeroProf.change_cap_upper, 0.0);
        assert.strictEqual(zeroProf.change_cap_lower, 0.0);
        assert.strictEqual(zeroProf.withdrawal_floor, 0.0);

        const page3 = await bootAppPage();
        await goTab(page3.doc, "settings");
        for (const id of zeroIds) {
          assert.strictEqual(
            page3.doc.getElementById(id).value,
            "0",
            `Reload must preserve 0 on #${id}`
          );
        }

        // 7. Visible bounds & empty validation (`failField`, zero PATCH)
        patchCalls = 0;
        fetchHook = async (urlStr, opts = {}) => {
          const method = String(opts.method || "GET").toUpperCase();
          if (urlStr.startsWith("/api/profile") && method === "PATCH") {
            patchCalls += 1;
          }
          if (urlStr.startsWith("/api/dashboard") && method === "GET") {
            dashCalls += 1;
          }
        };
        const invalidCases = [
          { id: "prof-swr-adjustment", badValues: ["-0.1", "200.1", ""] },
          { id: "prof-change-cap-upper", badValues: ["-0.1", "50.1", ""] },
          { id: "prof-change-cap-lower", badValues: ["-0.1", "50.1", ""] },
          { id: "prof-withdrawal-floor", badValues: ["-0.1", "100.1", ""] },
        ];
        const err3 = page3.doc.getElementById("profile-form-error");
        const badge3 = page3.doc.getElementById("profile-save-status");
        for (const tc of invalidCases) {
          const el = page3.doc.getElementById(tc.id);
          for (const bad of tc.badValues) {
            el.value = bad;
            el.dispatchEvent(new MiniEvent("input"));
            el.dispatchEvent(new MiniEvent("change"));
            await page3.doc.flush();
            assert.strictEqual(
              el.getAttribute("aria-invalid"),
              "true",
              `Expected aria-invalid="true" for #${tc.id}='${bad}'`
            );
            assert.strictEqual(err3.hidden, false, `Expected error banner visible for #${tc.id}='${bad}'`);
            assert.strictEqual(badge3.textContent, "Check highlighted field");
            assert.strictEqual(patchCalls, 0, `Invalid #${tc.id}='${bad}' must not PATCH`);
          }
          el.value = "0";
          el.dispatchEvent(new MiniEvent("input"));
        }
        const stillZeroProf = await (await appFetch("/api/profile")).json();
        assert.strictEqual(stillZeroProf.swr_adjustment, 0.0);
        assert.strictEqual(stillZeroProf.change_cap_upper, 0.0);
        assert.strictEqual(stillZeroProf.change_cap_lower, 0.0);
        assert.strictEqual(stillZeroProf.withdrawal_floor, 0.0);

        // 8. Hidden draft safety when switching back to `fixed`
        const swr3 = page3.doc.getElementById("prof-swr-adjustment");
        const policy3 = page3.doc.getElementById("prof-spending-policy");
        const wrap3 = page3.doc.getElementById("prof-guardrails-fields-wrap");
        swr3.value = "999";
        swr3.dispatchEvent(new MiniEvent("input"));
        policy3.value = "fixed";
        policy3.dispatchEvent(new MiniEvent("change"));
        await page3.doc.flush();

        assert.strictEqual(wrap3.hidden, false);
        assert.strictEqual(wrap3.classList.contains("is-mode-inactive"), true);
        assert.strictEqual(swr3.disabled, true);
        assert.strictEqual(err3.hidden, true);
        assert.strictEqual(badge3.textContent, "Saved · Projections update when you leave Settings");
        assert.strictEqual(patchCalls, 1);
        const fixedAgainProf = await (await appFetch("/api/profile")).json();
        assert.strictEqual(fixedAgainProf.spending_policy, "fixed");
        assert.strictEqual(fixedAgainProf.swr_adjustment, 0.0);

        // 9. Tab-exit deferred dashboard recalculation updates cone output
        const fixedDash = await (await appFetch("/api/dashboard")).json();
        const fixedCone = fixedDash.widgets.decumulation_tax_projection.retirement_wealth_cone;

        dashCalls = 0;
        policy3.value = "dynamic";
        policy3.dispatchEvent(new MiniEvent("input"));
        swr3.value = "150";
        swr3.dispatchEvent(new MiniEvent("input"));
        page3.doc.getElementById("prof-change-cap-upper").value = "15";
        page3.doc.getElementById("prof-change-cap-upper").dispatchEvent(new MiniEvent("input"));
        page3.doc.getElementById("prof-change-cap-lower").value = "10";
        page3.doc.getElementById("prof-change-cap-lower").dispatchEvent(new MiniEvent("input"));
        page3.doc.getElementById("prof-withdrawal-floor").value = "70";
        page3.doc.getElementById("prof-withdrawal-floor").dispatchEvent(new MiniEvent("input"));
        page3.doc.getElementById("prof-withdrawal-floor").dispatchEvent(new MiniEvent("change"));
        await page3.doc.flush();
        assert.strictEqual(dashCalls, 0, "Editing in Settings must defer GET /api/dashboard until tab exit");

        await goTab(page3.doc, "projections");
        assert.strictEqual(dashCalls, 1, "Leaving Settings after save must trigger 1 deferred GET /api/dashboard");

        const liveProf = page3.win.WC.state.payload.user_profile;
        assert.strictEqual(liveProf.spending_policy, "dynamic");
        assert.strictEqual(liveProf.swr_adjustment, 150.0);
        assert.strictEqual(liveProf.change_cap_upper, 15.0);
        assert.strictEqual(liveProf.change_cap_lower, 10.0);
        assert.strictEqual(liveProf.withdrawal_floor, 70.0);

        const dynCone =
          page3.win.WC.state.payload.widgets.decumulation_tax_projection.retirement_wealth_cone;
        assert(
          JSON.stringify(dynCone.p50) !== JSON.stringify(fixedCone.p50) ||
            dynCone.median_terminal_wealth !== fixedCone.median_terminal_wealth,
          "Custom guardrails must update retirement_wealth_cone after Settings tab exit"
        );

        assert.strictEqual(page3.httpErrors.length, 0, `Unexpected 5xx errors: ${page3.httpErrors.join(", ")}`);
        process.stdout.write(JSON.stringify({ success: true }));
        """,
    )
    assert res.get("success") is True


def test_constant_settings_controls_disable_in_place_and_roundtrip_invariant(
    live_gui_server: str, tmp_path: Path
):
    """
    Permanent GUI invariant for Constant Settings Controls (Disable-in-Place Over Mode-Driven Hiding):
      1. Sweeps Work status (`Working` <-> `Retired` across Person 1 & Person 2 + 1-person mode),
         Retirement planning mode (`fixed_both`, `solve_age`, `solve_spend`), `birth_year`
         (ages `40`, `64`, `68`), `retirement_spend_mode` (`match_current` vs `planned_budget`),
         `spending_policy` (`fixed` vs `dynamic`), `pension_annual` (`0` vs `24000`),
         `bootstrap_threshold_months` (`12` vs `0`), and `market_poll_interval` (`Daily` vs `Manual`).
      2. Asserts zero `.form-field`, `.form-grid`, `<fieldset>`, or `<details>` elements inside
         `#profile-form` and `#external-sources-settings-card` have `.hidden === true` outside
         `#person-2-fields-grid` (when `!hasPartner`) and `#prof-defensive-sweep-custom-wrap`
         (when `!== "__custom__"`).
      3. Asserts `#prof-retirement-planning-mode` keeps static `<option>` labels (`<= 24` chars,
         `hidden === false`), `#starting-estimates-accordion > summary` contains only `<span>`
         elements, inactive controls toggle `.disabled === true` + `.is-mode-inactive` with clear
         `.field-hint` reasons, and non-zero saved values round-trip intact across `PATCH /api/profile`.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const { doc, win, httpErrors } = await bootAppPage("#settings");
        const activeTz = doc.getElementById("prof-user-timezone")?.value || "America/New_York";
        const nowYr = Number(win.WC.fmt.todayIsoLocal(activeTz).slice(0, 4));
        const violations = [];

        const assertHiddenAndOptionInvariants = (phase) => {
          const hasPartner = Boolean(doc.getElementById("prof-has-partner")?.checked) &&
            String(doc.getElementById("prof-filing-status")?.value || "").toLowerCase() === "married_filing_jointly";
          const isCustomSweep = doc.getElementById("prof-defensive-sweep-select")?.value === "__custom__";
          for (const rootId of ["profile-form", "external-sources-settings-card"]) {
            const root = doc.getElementById(rootId);
            const containers = root ? root.querySelectorAll(".form-field, .form-grid, fieldset, details") : [];
            for (const el of containers) {
              if (!el.hidden) continue;
              if (el.id === "person-2-fields-grid" && !hasPartner) continue;
              if (el.id === "prof-defensive-sweep-custom-wrap" && !isCustomSweep) continue;
              violations.push(`${phase}: unexpected hidden container #${el.id || el.tagName}`);
            }
          }
          const modeSel = doc.getElementById("prof-retirement-planning-mode");
          const opts = modeSel ? Array.from(modeSel.querySelectorAll("option")) : [];
          const expectedLabels = [
            ["solve_age", "Target spend → solve age"],
            ["solve_spend", "Target age → solve spend"],
            ["fixed_both", "Enter both age & spend"],
          ];
          if (opts.length !== 3) {
            violations.push(`${phase}: expected 3 options on #prof-retirement-planning-mode, found ${opts.length}`);
          }
          opts.forEach((opt, idx) => {
            const [expVal, expLbl] = expectedLabels[idx] || ["", ""];
            const txt = (opt.textContent || "").trim();
            if (opt.value !== expVal || txt !== expLbl || txt.length > 24 || opt.hidden) {
              violations.push(`${phase}: option[${idx}] val=${opt.value} txt=${txt} hidden=${opt.hidden}`);
            }
          });
          const sumEl = Array.from(
            doc.getElementById("starting-estimates-accordion")?.children || []
          ).find((c) => c.tagName === "SUMMARY");
          const sumKids = Array.from(sumEl?.children || []);
          if (!sumEl || sumKids.length === 0 || sumKids.some((c) => c.tagName !== "SPAN")) {
            violations.push(`${phase}: #starting-estimates-accordion summary must contain only SPAN children`);
          }
        };

        const checkHintVisible = (hintId, phase) => {
          const h = doc.getElementById(hintId);
          if (!h || h.hidden || !(h.textContent || "").trim()) {
            violations.push(`${phase}: missing/empty hint #${hintId}`);
          }
        };

        const setField = async (id, val, isCheckbox = false) => {
          const el = doc.getElementById(id);
          if (isCheckbox) el.checked = Boolean(val);
          else el.value = String(val);
          el.dispatchEvent(new MiniEvent("input", { bubbles: true }));
          el.dispatchEvent(new MiniEvent("change", { bubbles: true }));
          await doc.flush();
        };

        // Seed non-zero saved values while every conditional group is active so round-trip preservation is tested
        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filing_status: "married_filing_jointly",
            has_partner: true,
            person_1_name: "Alex",
            person_2_name: "Sam",
            birth_year: nowYr - 64,
            spouse_birth_year: nowYr - 60,
            is_retired: false,
            spouse_is_retired: false,
            retirement_age: 66,
            spouse_retirement_age: 62,
            plan_end_age: 95,
            spouse_plan_end_age: 95,
            retirement_planning_mode: "fixed_both",
            retirement_spend_mode: "planned_budget",
            planned_retirement_spend: 92500,
            swr_target_pct: 3.75,
            pension_annual: 24000,
            pension_start_age: 62,
            pension_end_age: 88,
            pension_has_cola: true,
            spouse_pension_annual: 18000,
            spouse_pension_start_age: 64,
            spouse_pension_end_age: 90,
            spouse_pension_has_cola: true,
            joint_paycheck_p1_share_pct: 65,
            spending_policy: "dynamic",
            swr_adjustment: 115,
            change_cap_upper: 8.5,
            change_cap_lower: 4.0,
            withdrawal_floor: 82,
            aca_benchmark_premium: 19200,
            prior_2yr_magi: 275000,
            prior_1yr_magi: 245000,
            bootstrap_threshold_months: 12,
            starting_net_pay_annual: 142000,
            starting_trad_contrib_annual: 21500,
            starting_roth_hsa_contrib_annual: 11000,
            starting_spending_annual: 76000,
            market_poll_interval: "Daily",
            daily_update_time: "17:45",
          }),
        });
        await win.WC.api.refreshDashboard({ resetDirtyForms: true });
        await doc.flush();
        await goTab(doc, "settings");
        assertHiddenAndOptionInvariants("seeded-active-age64");

        // 1. Age 40: ACA enabled, IRMAA lookbacks disabled in place with age-63 hint
        await setField("prof-birth-year", nowYr - 40);
        await setField("prof-spouse-birth-year", nowYr - 38);
        assertHiddenAndOptionInvariants("age-40");
        if (doc.getElementById("prof-aca-premium").disabled || !doc.getElementById("prof-magi-2yr").disabled || !doc.getElementById("prof-magi-1yr").disabled) {
          violations.push("age-40: expected ACA enabled and MAGI lookbacks disabled");
        }
        checkHintVisible("prof-magi-2yr-hint", "age-40");
        checkHintVisible("prof-magi-1yr-hint", "age-40");

        // 2. Age 64: both ACA and IRMAA lookbacks enabled
        await setField("prof-birth-year", nowYr - 64);
        await setField("prof-spouse-birth-year", nowYr - 64);
        assertHiddenAndOptionInvariants("age-64");
        if (doc.getElementById("prof-aca-premium").disabled || doc.getElementById("prof-magi-2yr").disabled || doc.getElementById("prof-magi-1yr").disabled) {
          violations.push("age-64: expected both ACA and MAGI lookbacks enabled");
        }

        // 3. Age 68: ACA disabled in place (Medicare), IRMAA lookbacks enabled
        await setField("prof-birth-year", nowYr - 68);
        await setField("prof-spouse-birth-year", nowYr - 68);
        await setField("prof-ret-age", 70);
        await setField("prof-spouse-ret-age", 69);
        assertHiddenAndOptionInvariants("age-68");
        if (!doc.getElementById("prof-aca-premium").disabled || doc.getElementById("prof-magi-2yr").disabled) {
          violations.push("age-68: expected ACA disabled and MAGI enabled");
        }
        checkHintVisible("prof-aca-premium-hint", "age-68");

        // 4. Planning modes (`solve_age`, `solve_spend`, `fixed_both`) & `retirement_spend_mode`
        await setField("prof-birth-year", nowYr - 45);
        await setField("prof-spouse-birth-year", nowYr - 43);
        await setField("prof-ret-age", 61);
        await setField("prof-spouse-ret-age", 59);

        await setField("prof-retirement-planning-mode", "solve_age");
        assertHiddenAndOptionInvariants("mode-solve-age");
        if (!doc.getElementById("prof-ret-age").disabled || !doc.getElementById("prof-spouse-ret-age").disabled) {
          violations.push("solve_age: expected retirement age inputs disabled");
        }
        checkHintVisible("prof-ret-age-hint", "mode-solve-age");
        checkHintVisible("prof-spouse-ret-age-hint", "mode-solve-age");

        await setField("prof-retirement-planning-mode", "solve_spend");
        assertHiddenAndOptionInvariants("mode-solve-spend");
        if (!doc.getElementById("prof-retirement-spend-mode").disabled || !doc.getElementById("prof-planned-retirement-spend").disabled) {
          violations.push("solve_spend: expected spend mode and planned budget disabled");
        }
        checkHintVisible("prof-retirement-spend-mode-hint", "mode-solve-spend");
        checkHintVisible("prof-planned-retirement-spend-hint", "mode-solve-spend");

        await setField("prof-retirement-planning-mode", "fixed_both");
        await setField("prof-retirement-spend-mode", "match_current");
        assertHiddenAndOptionInvariants("spend-match-current");
        if (!doc.getElementById("prof-planned-retirement-spend").disabled) {
          violations.push("match_current: expected planned retirement spend disabled");
        }
        checkHintVisible("prof-planned-retirement-spend-hint", "spend-match-current");

        // 5. Spending policy (`fixed` vs `dynamic`), pensions (`0` vs `24000`), bootstrap (`0` vs `12`), polling (`Manual` vs `Daily`)
        await setField("prof-spending-policy", "fixed");
        await setField("prof-pension", 0);
        await setField("prof-spouse-pension", 0);
        await setField("prof-bootstrap-threshold", 0);
        await setField("market-poll-select", "Manual");
        assertHiddenAndOptionInvariants("inactive-guardrails-pension-bootstrap-manual");
        for (const id of [
          "prof-swr-adjustment",
          "prof-change-cap-upper",
          "prof-change-cap-lower",
          "prof-withdrawal-floor",
          "prof-pension-start",
          "prof-pension-cola",
          "prof-pension-end",
          "prof-spouse-pension-start",
          "prof-spouse-pension-cola",
          "prof-spouse-pension-end",
          "prof-starting-net-pay",
          "prof-starting-trad-contrib",
          "prof-starting-roth-contrib",
          "prof-starting-spending",
          "daily-update-time-input",
        ]) {
          if (!doc.getElementById(id)?.disabled) {
            violations.push(`inactive-sweep: expected #${id} disabled`);
          }
        }
        for (const hId of [
          "prof-swr-adjustment-hint",
          "prof-p1-pension-end-hint",
          "prof-p2-pension-end-hint",
          "prof-starting-net-pay-hint",
          "prof-starting-spending-hint",
          "daily-update-time-hint",
        ]) {
          checkHintVisible(hId, "inactive-sweep");
        }

        // 6. Work status `Retired` across Person 1 and Person 2 (disables `solve_age` option & SWR in `fixed_both`)
        await setField("prof-is-retired", "true");
        await setField("prof-spouse-is-retired", "true");
        assertHiddenAndOptionInvariants("both-retired");
        const solveAgeOpt = doc.querySelector('#prof-retirement-planning-mode option[value="solve_age"]');
        if (!solveAgeOpt?.disabled || solveAgeOpt?.hidden || !doc.getElementById("prof-swr").disabled) {
          violations.push("both-retired: expected solve_age option disabled (not hidden) and #prof-swr disabled in fixed_both");
        }
        checkHintVisible("prof-swr-hint", "both-retired");
        checkHintVisible("prof-joint-pay-share-hint", "both-retired");

        // 7. Structural 1-person toggle (`!hasPartner`) + custom sweep toggle (`__custom__`)
        await setField("prof-has-partner", false, true);
        assertHiddenAndOptionInvariants("single-person");
        if (!doc.getElementById("person-2-fields-grid")?.hidden) {
          violations.push("single-person: expected #person-2-fields-grid hidden when !hasPartner");
        }
        await setField("prof-has-partner", true, true);
        doc.getElementById("prof-defensive-sweep-custom").value = "SHV";
        await setField("prof-defensive-sweep-select", "__custom__");
        assertHiddenAndOptionInvariants("custom-sweep");
        await setField("prof-defensive-sweep-select", "BIL");
        assertHiddenAndOptionInvariants("restored-partner");

        // Verify every non-zero saved value round-tripped intact across all disabled mode transitions!
        const finalProf = await (await appFetch("/api/profile")).json();

        process.stdout.write(JSON.stringify({
          httpErrors,
          violations,
          finalProf,
        }));
        """,
    )
    assert res["httpErrors"] == []
    assert res["violations"] == [], "Constant Settings Controls violations:\n" + "\n".join(res["violations"])
    fp = res["finalProf"]
    assert fp["retirement_age"] == 61
    assert fp["spouse_retirement_age"] == 59
    assert fp["planned_retirement_spend"] == pytest.approx(92500.0)
    assert fp["swr_target_pct"] == pytest.approx(3.75)
    assert fp["pension_start_age"] == 62
    assert fp["pension_end_age"] == 88
    assert fp["pension_has_cola"] is True
    assert fp["spouse_pension_start_age"] == 64
    assert fp["spouse_pension_end_age"] == 90
    assert fp["spouse_pension_has_cola"] is True
    assert fp["joint_paycheck_p1_share_pct"] == pytest.approx(65.0)
    assert fp["swr_adjustment"] == pytest.approx(115.0)
    assert fp["change_cap_upper"] == pytest.approx(8.5)
    assert fp["change_cap_lower"] == pytest.approx(4.0)
    assert fp["withdrawal_floor"] == pytest.approx(82.0)
    assert fp["aca_benchmark_premium"] == pytest.approx(19200.0)
    assert fp["prior_2yr_magi"] == pytest.approx(275000.0)
    assert fp["prior_1yr_magi"] == pytest.approx(245000.0)
    assert fp["starting_net_pay_annual"] == pytest.approx(142000.0)
    assert fp["starting_trad_contrib_annual"] == pytest.approx(21500.0)
    assert fp["starting_roth_hsa_contrib_annual"] == pytest.approx(11000.0)
    assert fp["starting_spending_annual"] == pytest.approx(76000.0)
    assert fp["daily_update_time"] == "17:45"
