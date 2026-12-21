"""
Tests for Issue #22: Interactive 5-Stage Stepper on Projections, Prominent Settings Control,
and Smooth Stage-Transition Notice.

Covers:
1. Database schema and persistence for `last_seen_auto_stage`.
2. Lifecycle stage transition notice computation and suppression rules.
3. API profile endpoints for `stage_override` and `last_seen_auto_stage`.
4. DOM interactive stepper bar rendering, active highlighting, and auto-detected stage badging.
5. 1-click stage switching and two-way synchronization with `#prof-stage-override` in Settings.
6. Friendly dismissible transition notice appearance, messaging, and dismissal.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests._gui_dom_harness import (
    _run_node_gui_scenario,
    live_gui_server,
)

__all__ = ["live_gui_server"]
from ebenezer.database import (
    get_user_profile,
    init_database,
    update_user_profile,
)
from ebenezer.finance.lifecycle import (
    compute_lifecycle_telemetry,
    detect_life_stage,
)
from ebenezer.main import app


# ---------------------------------------------------------------------------
# 1. Database & Profile Model Tests
# ---------------------------------------------------------------------------

def test_last_seen_auto_stage_persistence_and_validation(tmp_path: Path):
    db_path = tmp_path / "test_stage.db"
    init_database(db_path=db_path)

    prof = get_user_profile(db_path=db_path)
    # Default profile initialized to auto-detected stage
    assert prof["last_seen_auto_stage"] in (1, 2, 3, 4, 5)

    # Valid update
    updated = update_user_profile({"last_seen_auto_stage": 4}, db_path=db_path)
    assert updated["last_seen_auto_stage"] == 4

    prof_reloaded = get_user_profile(db_path=db_path)
    assert prof_reloaded["last_seen_auto_stage"] == 4

    # Clearing/resetting to None
    updated_reset = update_user_profile({"last_seen_auto_stage": 0}, db_path=db_path)
    assert updated_reset["last_seen_auto_stage"] is None

    # Invalid values raise ValueError
    with pytest.raises(ValueError, match="Invalid last_seen_auto_stage"):
        update_user_profile({"last_seen_auto_stage": 6}, db_path=db_path)

    with pytest.raises(ValueError, match="Invalid last_seen_auto_stage"):
        update_user_profile({"last_seen_auto_stage": -1}, db_path=db_path)


# ---------------------------------------------------------------------------
# 2. Lifecycle Engine Transition Notice Tests
# ---------------------------------------------------------------------------

def test_lifecycle_transition_notice_rules():
    # 1. When last_seen == auto_stage, no notice is generated
    det_same = detect_life_stage(
        age=48,
        retirement_age=54,
        is_retired=False,
        stage_override=0,
        last_seen_auto_stage=1,
    )
    assert det_same["auto_detected_stage"] == 1
    assert det_same["transition_notice"] is None

    # 2. When last_seen != auto_stage and stage_override is 0, notice is generated
    # Household age 50, ret_age 54 (years_to_ret = 4 <= 5 -> auto_stage = 2)
    det_trans = detect_life_stage(
        age=50,
        retirement_age=54,
        is_retired=False,
        stage_override=0,
        last_seen_auto_stage=1,
    )
    assert det_trans["auto_detected_stage"] == 2
    assert det_trans["transition_notice"] is not None
    notice = det_trans["transition_notice"]
    assert notice["prior_stage"] == 1
    assert notice["prior_stage_name"] == "Accumulation"
    assert notice["new_stage"] == 2
    assert notice["new_stage_name"] == "Pre-Retirement Transition"
    assert "transitioned from Accumulation to Pre-Retirement Transition" in notice["message"]
    assert "preview any other stage anytime using the stage bar above" in notice["message"]

    # 3. When stage_override is active (preview mode), notice is suppressed
    det_override = detect_life_stage(
        age=50,
        retirement_age=54,
        is_retired=False,
        stage_override=3,
        last_seen_auto_stage=1,
    )
    assert det_override["auto_detected_stage"] == 2
    assert det_override["active_stage"] == 3
    assert det_override["is_overridden"] is True
    assert det_override["transition_notice"] is None

    # 4. When last_seen_auto_stage is None or 0, notice is suppressed
    det_none = detect_life_stage(
        age=50,
        retirement_age=54,
        is_retired=False,
        stage_override=0,
        last_seen_auto_stage=None,
    )
    assert det_none["transition_notice"] is None


def test_lifecycle_telemetry_wires_transition_notice(tmp_path: Path):
    db_path = tmp_path / "test_telemetry.db"
    init_database(db_path=db_path)
    profile = get_user_profile(db_path=db_path)
    profile["last_seen_auto_stage"] = 1
    profile["age"] = 50
    profile["retirement_age"] = 54
    profile["spouse_age"] = 50
    profile["spouse_retirement_age"] = 54
    profile["is_retired"] = False
    profile["spouse_is_retired"] = False
    profile["stage_override"] = 0
    buckets = {
        "trad_bal": 200000.0,
        "person_1_trad_bal": 200000.0,
        "person_2_trad_bal": 0.0,
        "roth_bal": 100000.0,
        "taxable_bal": 150000.0,
        "cash_bal": 50000.0,
        "net_worth": 500000.0,
        "liquid_net_worth": 500000.0,
        "taxable_basis_total": 120000.0,
        "overall_allocation": {"stock_pct": 70.0, "bond_pct": 20.0, "cash_pct": 10.0},
    }
    cash_flow = {
        "true_normalized_annual_run_rate": 80000.0,
        "annual_savings": 40000.0,
        "savings_rate_pct": 33.3,
    }
    res = compute_lifecycle_telemetry(profile, buckets, cash_flow)
    assert "stage_detection" in res
    assert res["stage_detection"]["transition_notice"] is not None
    assert res["stage_detection"]["transition_notice"]["new_stage"] == 2


# ---------------------------------------------------------------------------
# 3. API Integration Tests
# ---------------------------------------------------------------------------

def test_api_stage_override_and_transition_notice(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "test_api_stage.db"
    init_database(db_path=db_path)
    monkeypatch.setenv("EBENEZER_DB_PATH", str(db_path))

    client = TestClient(app)

    # 1. PATCH stage_override
    patch_res = client.patch("/api/profile", json={"stage_override": 3})
    assert patch_res.status_code == 200
    assert patch_res.json()["stage_override"] == 3

    # 2. Reset stage_override with 0
    reset_res = client.patch("/api/profile", json={"stage_override": 0})
    assert reset_res.status_code == 200
    assert reset_res.json()["stage_override"] is None

    # 3. Acknowledge stage transition via last_seen_auto_stage
    ack_res = client.patch("/api/profile", json={"last_seen_auto_stage": 2})
    assert ack_res.status_code == 200
    assert ack_res.json()["last_seen_auto_stage"] == 2


# ---------------------------------------------------------------------------
# 4. End-to-End DOM GUI Tests
# ---------------------------------------------------------------------------

def test_gui_stage_stepper_settings_sync_and_transition_notice(
    live_gui_server: str, tmp_path: Path
):
    """
    Verifies single-location life-stage selection, 4-digit birth year inputs, and transition notice in real rendered DOM:
    1. Projections renders active stage badge + 1-line #stage-headline-strip with zero .stage-stepper-bar clutter.
    2. Settings renders #prof-stage-override as a normal 1-column .form-field inside .form-grid (no .prominent-stage-box) with #btn-stage-override-info / #stage-override-popover, and hides #dashboard-grid on Settings.
    3. Changing #prof-stage-override in Settings updates Projections and displays .stage-preview-banner + #btn-reset-stage-override.
    4. 4-digit #prof-birth-year and #prof-spouse-birth-year control conditional ACA/IRMAA visibility and age hints with zero synthetic YYYY-01-01 dates.
    5. Clicking #btn-reset-stage-override resets stage_override to 0 and clears .stage-preview-banner.
    6. When last_seen_auto_stage != auto_detected_stage, transition notice is displayed and dismissed cleanly via 'Got it'.
    """
    res = _run_node_gui_scenario(
        tmp_path,
        live_gui_server,
        r"""
        const assert = require("assert");
        const { doc, win } = await bootAppPage();
        await goTab(doc, "projections");

        // 1. Verify Projections Lifecycle card has no .stage-stepper-bar and renders 1-line #stage-headline-strip
        assert(doc.querySelector(".stage-stepper-bar") === null, ".stage-stepper-bar must be removed from Projections");
        assert(doc.querySelector("[data-stage-pill]") === null, "[data-stage-pill] buttons must be removed from Projections");
        const headlineStrip = doc.getElementById("stage-headline-strip");
        assert(Boolean(headlineStrip), "Projections must render 1-line #stage-headline-strip");
        assert(Boolean(headlineStrip.querySelector(".stage-headline-text")), "#stage-headline-strip missing .stage-headline-text");
        assert(Boolean(headlineStrip.querySelector('[data-goto-profile-settings="true"]')), "#stage-headline-strip missing Settings link");

        // 2. Switch to Settings: verify #dashboard-grid is hidden (no redundant Data & Updates card), no .prominent-stage-box, and #prof-stage-override lives inside .form-grid with info popover
        await goTab(doc, "settings");
        const gridEl = doc.getElementById("dashboard-grid");
        assert(gridEl.hidden === true && gridEl.innerHTML === "", "#dashboard-grid must be hidden and empty on Settings");
        assert(doc.querySelector('[data-widget-id="sync_and_polling_status"]') === null, "Redundant Data & Updates card must not render on Settings");
        assert(doc.querySelector(".prominent-stage-box") === null, ".prominent-stage-box must be removed from Settings");

        const stageSelect = doc.getElementById("prof-stage-override");
        assert(Boolean(stageSelect), "#prof-stage-override must exist on Settings");
        assert(Boolean(stageSelect.closest(".form-grid")), "#prof-stage-override must live inside a normal .form-grid");
        assert(Boolean(doc.getElementById("btn-stage-override-info")), "#btn-stage-override-info must exist");
        assert(Boolean(doc.getElementById("stage-override-popover")), "#stage-override-popover must exist");

        // Select Stage 3 in Settings and verify Projections shows Previewing: Early Retirement
        stageSelect.value = "3";
        stageSelect.dispatchEvent(new MiniEvent("change"));
        await doc.flush();

        await goTab(doc, "projections");
        const previewBanner = doc.querySelector(".stage-preview-banner");
        assert(Boolean(previewBanner), "Preview banner must appear when stage_override > 0");
        assert(previewBanner.textContent.includes("Previewing: Early Retirement"), "Preview banner text mismatch");

        // 3. Return to Settings: verify conditional field tucking, 4-digit birth year inputs, and silent auto-save
        await goTab(doc, "settings");
        assert(stageSelect.value === "3", `Settings #prof-stage-override should be '3', got '${stageSelect.value}'`);

        const saveBadge = doc.getElementById("profile-save-status");
        assert(Boolean(saveBadge), "#profile-save-status must exist in Settings profile header");
        assert(doc.getElementById("btn-save-profile") === null, "Manual #btn-save-profile must be removed");
        assert(doc.getElementById("profile-sticky-save-bar") === null, "#profile-sticky-save-bar must be removed");
        assert(doc.getElementById("prof-birth-date") === null, "Legacy #prof-birth-date must be removed");
        assert(doc.getElementById("prof-spouse-birth-date") === null, "Legacy #prof-spouse-birth-date must be removed");

        const origSnapshot = await (await appFetch("/api/profile")).json();

        const p1RetSel = doc.getElementById("prof-is-retired");
        p1RetSel.value = "true";
        p1RetSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert(
          doc.getElementById("prof-ret-age-wrap").hidden === false &&
            doc.getElementById("prof-ret-age").disabled === true,
          "#prof-ret-age must disable in place when retired"
        );
        assert(doc.getElementById("prof-annual-income") === null, "Legacy #prof-annual-income must be removed from Settings");
        assert(doc.getElementById("prof-emp-plan-bal") === null, "Legacy #prof-emp-plan-bal must be removed from Settings");
        assert(
          saveBadge.textContent === "Saved · Projections update when you leave Settings",
          "#profile-save-status must show deferred projection update notice after change"
        );

        const p1PenInp = doc.getElementById("prof-pension");
        p1PenInp.value = "0";
        p1PenInp.dispatchEvent(new MiniEvent("input"));
        assert(
          doc.getElementById("prof-p1-pension-start-wrap").hidden === false &&
            doc.getElementById("prof-pension-start").disabled === true &&
            doc.getElementById("prof-pension-cola").disabled === true,
          "Pension start/COLA controls must disable in place at $0"
        );
        assert(
          doc.getElementById("prof-p1-pension-end-wrap").hidden === false &&
            doc.getElementById("prof-pension-end").disabled === true,
          "Pension end control must disable in place at $0"
        );
        p1PenInp.value = "12000";
        p1PenInp.dispatchEvent(new MiniEvent("input"));
        assert(
          doc.getElementById("prof-p1-pension-start-wrap").hidden === false &&
            doc.getElementById("prof-pension-start").disabled === false &&
            doc.getElementById("prof-pension-cola").disabled === false,
          "Pension start/COLA controls must enable when > 0"
        );
        assert(
          doc.getElementById("prof-p1-pension-end-wrap").hidden === false &&
            doc.getElementById("prof-pension-end").disabled === false,
          "Pension end control must enable when > 0"
        );

        const partnerChk = doc.getElementById("prof-has-partner");
        partnerChk.checked = false;
        partnerChk.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert(doc.getElementById("person-2-fields-grid").hidden === true, "#person-2-fields-grid must hide when unchecked");
        partnerChk.checked = true;
        partnerChk.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert(doc.getElementById("person-2-fields-grid").hidden === false, "#person-2-fields-grid must show when checked");

        const p2RetSel = doc.getElementById("prof-spouse-is-retired");
        p2RetSel.value = "true";
        p2RetSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert(
          doc.getElementById("prof-spouse-ret-age-wrap").hidden === false &&
            doc.getElementById("prof-spouse-ret-age").disabled === true,
          "#prof-spouse-ret-age must disable in place when spouse retired"
        );
        assert(doc.getElementById("prof-spouse-income") === null, "Legacy #prof-spouse-income must be removed from Settings");
        assert(doc.getElementById("prof-spouse-emp-plan-bal") === null, "Legacy #prof-spouse-emp-plan-bal must be removed from Settings");

        const spendSel = doc.getElementById("prof-retirement-spend-mode");
        spendSel.value = "match_current";
        spendSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert(
          doc.getElementById("prof-planned-retirement-spend-wrap").hidden === false &&
            doc.getElementById("prof-planned-retirement-spend").disabled === true,
          "#prof-planned-retirement-spend must disable in place on match_current"
        );
        spendSel.value = "planned_budget";
        spendSel.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert(
          doc.getElementById("prof-planned-retirement-spend-wrap").hidden === false &&
            doc.getElementById("prof-planned-retirement-spend").disabled === false,
          "#prof-planned-retirement-spend must enable on planned_budget"
        );

        const yrNow = new Date().getUTCFullYear();
        const p1ByInp = doc.getElementById("prof-birth-year");
        const p2ByInp = doc.getElementById("prof-spouse-birth-year");
        p1ByInp.value = String(yrNow - 66);
        p2ByInp.value = String(yrNow - 66);
        p1ByInp.dispatchEvent(new MiniEvent("input"));
        assert(doc.getElementById("prof-p1-age-hint").textContent === "Age 66", "Person 1 age hint should display Age 66");
        assert(
          doc.getElementById("prof-aca-premium-wrap").hidden === false &&
            doc.getElementById("prof-aca-premium").disabled === true,
          "ACA input must disable in place when all active ages >= 65"
        );
        assert(
          doc.getElementById("prof-magi-2yr-wrap").hidden === false &&
            doc.getElementById("prof-magi-2yr").disabled === false,
          "MAGI 2yr input must enable at >= 63"
        );
        assert(
          doc.getElementById("prof-magi-1yr-wrap").hidden === false &&
            doc.getElementById("prof-magi-1yr").disabled === false,
          "MAGI 1yr input must enable at >= 63"
        );

        p1ByInp.value = String(yrNow - 50);
        p2ByInp.value = String(yrNow - 50);
        p1ByInp.dispatchEvent(new MiniEvent("input"));
        assert(doc.getElementById("prof-p1-age-hint").textContent === "Age 50", "Person 1 age hint should display Age 50");
        assert(
          doc.getElementById("prof-aca-premium-wrap").hidden === false &&
            doc.getElementById("prof-aca-premium").disabled === false,
          "ACA input must enable under age 65"
        );
        assert(
          doc.getElementById("prof-magi-2yr-wrap").hidden === false &&
            doc.getElementById("prof-magi-2yr").disabled === true,
          "MAGI 2yr input must disable in place under age 63 when stage_override != 4"
        );
        assert(
          doc.getElementById("prof-magi-1yr-wrap").hidden === false &&
            doc.getElementById("prof-magi-1yr").disabled === true,
          "MAGI 1yr input must disable in place under age 63 when stage_override != 4"
        );

        // Restore original profile fields via auto-save on change, then set #prof-stage-override to 4 (which enables MAGI lookbacks!) and leave Settings
        p1RetSel.value = origSnapshot.is_retired ? "true" : "false";
        p2RetSel.value = origSnapshot.spouse_is_retired ? "true" : "false";
        p1PenInp.value = String(origSnapshot.pension_annual ?? 0);
        spendSel.value = origSnapshot.retirement_spend_mode || "match_current";
        p1ByInp.value = String(origSnapshot.birth_year);
        p2ByInp.value = String(origSnapshot.spouse_birth_year);
        stageSelect.value = "4";
        stageSelect.dispatchEvent(new MiniEvent("change"));
        await doc.flush();
        assert(
          doc.getElementById("prof-magi-2yr-wrap").hidden === false &&
            doc.getElementById("prof-magi-2yr").disabled === false,
          "MAGI 2yr input must enable when previewing Stage 4"
        );
        assert(
          doc.getElementById("prof-magi-1yr-wrap").hidden === false &&
            doc.getElementById("prof-magi-1yr").disabled === false,
          "MAGI 1yr input must enable when previewing Stage 4"
        );

        // Check Projections: leaving Settings runs single deferred recalculation and renders Stage 4
        await goTab(doc, "projections");
        assert(doc.getElementById("dashboard-grid").hidden === false, "#dashboard-grid must unhide when returning to Projections");
        assert(Boolean(doc.querySelector('[data-stage-calculator="stage4-ss-claiming"]')), "Stage 4 calculator must render after Settings save");

        // 5. Click 'Reset to auto-detected stage'
        const resetBtn = doc.getElementById("btn-reset-stage-override");
        assert(Boolean(resetBtn), "#btn-reset-stage-override must exist in preview banner");
        resetBtn.click();
        await doc.flush();

        const previewBannerAfterReset = doc.querySelector(".stage-preview-banner");
        assert(!previewBannerAfterReset, "Preview banner must disappear after returning to auto-detected stage");
        await goTab(doc, "settings");
        assert(doc.getElementById("prof-stage-override").value === "0", "#prof-stage-override must reset to '0'");
        await goTab(doc, "projections");

        // 6. Test Stage Transition Notice:
        // Set is_retired = true and spouse_is_retired = true so auto_detected_stage transitions to 3 (Early Retirement), while last_seen_auto_stage is 1
        await appFetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ is_retired: true, spouse_is_retired: true, stage_override: 0, last_seen_auto_stage: 1 })
        });
        doc.getElementById("btn-refresh-now").click();
        await doc.flush();

        const transitionNotice = doc.querySelector(".stage-transition-notice");
        assert(Boolean(transitionNotice), "Transition notice must appear when last_seen_auto_stage != auto_detected_stage");
        assert(transitionNotice.textContent.includes("Your plan transitioned from"), "Transition notice text missing header");
        assert(transitionNotice.textContent.includes("Accumulation"), "Transition notice should mention prior stage Accumulation");

        const gotItBtn = doc.querySelector('[data-dismiss-transition-notice]');
        assert(Boolean(gotItBtn), "Transition notice must have 'Got it' dismiss button");

        // Dismiss notice
        gotItBtn.click();
        await doc.flush();

        const transitionNoticeDismissed = doc.querySelector(".stage-transition-notice");
        assert(!transitionNoticeDismissed, "Transition notice should be dismissed after clicking 'Got it'");

        process.stdout.write(JSON.stringify({ success: true }));
        """,
    )
    assert res.get("success") is True
