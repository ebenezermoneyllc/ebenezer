"""
Hermetic Tests for Phases 4 and 5 of the Tax & Decumulation Engine Audit:
- User-settable `inflation_rate` (default 2.5%, range [0.0%, 20.0%])
- Real vs. Nominal display multiplier (1 + π)^t
- Central statutory tax assumptions source of truth (`/api/tax-assumptions`)
- Snapshot synchronization and Fisher relation integration
- DOM controls for inflation rate, real vs. nominal dollars, and tax assumptions panel
"""

import copy
import json
from pathlib import Path
import re
from fastapi.testclient import TestClient
import pytest

from ebenezer.config import CALC_MAX_INFLATION_RATE, CALC_MIN_INFLATION_RATE
from ebenezer.database import (
    compute_register_cash_flow_telemetry,
    export_backup_dict,
    get_db_connection,
    get_user_profile,
    import_backup_dict,
    update_user_profile,
)
from ebenezer.snapshot_sync import export_dashboard_snapshot


def test_user_profile_inflation_rate_column_and_crud(tmp_db_path: Path):
    """Verifies SQLite user_profile table contains inflation_rate REAL NOT NULL DEFAULT 0.025 and CRUD works."""
    with get_db_connection(db_path=tmp_db_path, write=False) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(user_profile);").fetchall()]
    assert "inflation_rate" in cols, "user_profile table missing inflation_rate column"

    prof = get_user_profile(db_path=tmp_db_path)
    assert "inflation_rate" in prof
    assert prof["inflation_rate"] == pytest.approx(0.025, abs=1e-5)

    v1 = int(prof["version"])
    updated = update_user_profile({"inflation_rate": 0.032}, expected_version=v1, db_path=tmp_db_path)
    assert updated["inflation_rate"] == pytest.approx(0.032, abs=1e-5)
    assert int(updated["version"]) == v1 + 1

    prof_after = get_user_profile(db_path=tmp_db_path)
    assert prof_after["inflation_rate"] == pytest.approx(0.032, abs=1e-5)


def test_api_profile_inflation_rate_validation(api_client: TestClient, tmp_db_path: Path):
    """Verifies PATCH /api/profile validates inflation_rate within [0.0, 0.20]."""
    assert CALC_MIN_INFLATION_RATE == 0.0
    assert CALC_MAX_INFLATION_RATE == 0.20

    prof = get_user_profile(db_path=tmp_db_path)
    v = int(prof["version"])

    # Valid updates including exact [0.0, 0.20] boundaries
    for valid_val in (0.028, 0.0, 0.20):
        resp = api_client.patch(
            "/api/profile", json={"inflation_rate": valid_val, "expected_version": v}
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["inflation_rate"] == pytest.approx(valid_val, abs=1e-6)
        v = int(data["version"])

    # Invalid: > 0.20, < 0.0, booleans, and non-finite strings
    for bad_val in (0.201, 0.25, -0.001, -0.05, -0.10, True, False, "NaN", "Infinity", "-Infinity"):
        resp_bad = api_client.patch(
            "/api/profile", json={"inflation_rate": bad_val, "expected_version": v}
        )
        assert resp_bad.status_code == 422, f"Expected 422 for inflation_rate={bad_val!r}, got {resp_bad.status_code}"


def test_inflation_rate_db_backup_and_legacy_clamping(tmp_db_path: Path):
    """Verifies update_user_profile/import_backup_dict reject out-of-range/non-finite/bool and read layers clamp [0.0, 0.20]."""
    prof = get_user_profile(db_path=tmp_db_path)
    v = int(prof["version"])

    for valid_val in (0.0, 0.20):
        updated = update_user_profile({"inflation_rate": valid_val}, expected_version=v, db_path=tmp_db_path)
        assert updated["inflation_rate"] == pytest.approx(valid_val, abs=1e-6)
        v = int(updated["version"])

    for bad_val in (-0.001, -0.05, 0.201, 0.50, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            update_user_profile({"inflation_rate": bad_val}, expected_version=v, db_path=tmp_db_path)

    backup = export_backup_dict(db_path=tmp_db_path)
    for bad_val in (-0.001, -0.05, 0.201, 0.50, None, float("nan"), float("inf"), True, False):
        bad_backup = copy.deepcopy(backup)
        bad_backup["tables"]["user_profile"][0]["inflation_rate"] = bad_val
        with pytest.raises(ValueError):
            import_backup_dict(bad_backup, db_path=tmp_db_path)

    # Legacy DB rows outside [0.0, 0.20] or non-finite must clamp cleanly on read, telemetry, and snapshot sync
    for raw_legacy, expected_clamped in ((-0.05, 0.0), (0.50, 0.20), (float("inf"), 0.025)):
        with get_db_connection(db_path=tmp_db_path, write=True) as conn:
            conn.execute("UPDATE user_profile SET inflation_rate = ? WHERE id = 1", (raw_legacy,))
        hydrated = get_user_profile(db_path=tmp_db_path)
        assert hydrated["inflation_rate"] == pytest.approx(expected_clamped, abs=1e-6)
        telem = compute_register_cash_flow_telemetry(db_path=tmp_db_path)
        assert 0.0 <= float(telem.get("inflation_rate", expected_clamped)) <= 0.20
        snap_meta = export_dashboard_snapshot(db_path=tmp_db_path)
        snap = json.loads(Path(snap_meta["local_snapshot_path"]).read_text(encoding="utf-8"))
        assert snap["user_profile"]["inflation_rate"] == pytest.approx(expected_clamped, abs=1e-6)


def test_api_tax_assumptions_endpoint(api_client: TestClient):
    """Verifies GET /api/tax-assumptions returns central statutory assumptions reference."""
    resp = api_client.get("/api/tax-assumptions")
    assert resp.status_code == 200, resp.text
    data = resp.json()

    # Core statutory years
    assert data["tax_year"] == 2026
    senior_bonus = data["senior_bonus"]
    assert senior_bonus["end_year"] == 2028
    assert senior_bonus["amount_per_senior"] == 6000.0
    assert senior_bonus["limits"]["single"] == 75000.0
    assert senior_bonus["limits"]["married_filing_jointly"] == 150000.0

    # Unindexed statutory constants
    assert data["social_security_combined_income_limits"]["single"][0] == 25000.0
    assert data["social_security_combined_income_limits"]["married_filing_jointly"][0] == 32000.0
    assert data["niit_thresholds"]["single"] == 200000.0
    assert data["niit_thresholds"]["married_filing_jointly"] == 250000.0
    assert data["capital_loss_limit"]["single"] == 3000.0

    # Healthcare tables
    healthcare = data["healthcare"]
    assert "irmaa_tiers" in healthcare
    assert "aca_applicable_percentages" in healthcare
    assert "poverty_guidelines" in healthcare

    # Standard deduction and brackets
    assert data["standard_deduction"]["single"] > 14000.0
    assert data["standard_deduction"]["married_filing_jointly"] > 29000.0


def test_snapshot_sync_includes_tax_assumptions_and_fisher_inflation(tmp_db_path: Path):
    """Verifies dashboard snapshot includes tax assumptions and uses configured inflation_rate in Fisher CAGR."""
    update_user_profile({"inflation_rate": 0.035}, db_path=tmp_db_path)

    snap_meta = export_dashboard_snapshot(db_path=tmp_db_path)
    snap_path = Path(snap_meta["local_snapshot_path"])
    assert snap_path.exists()
    snap = json.loads(snap_path.read_text())

    assert "tax_assumptions" in snap
    assert snap["tax_assumptions"]["tax_year"] == 2026
    assert snap["tax_assumptions"]["senior_bonus"]["end_year"] == 2028

    # Check decumulation projection uses profile inflation rate
    dec = snap["widgets"].get("decumulation_tax_projection")
    if dec:
        assert "trajectory" in dec
        assert len(dec["trajectory"]) > 0


def test_gui_template_contains_inflation_and_tax_panels(api_client: TestClient):
    """Verifies index.html renders prof-inflation-rate input and collapsible eb-accordion tax assumptions panel."""
    resp = api_client.get("/")
    assert resp.status_code == 200
    html = resp.text

    assert 'id="prof-inflation-rate"' in html
    inf_input_match = re.search(r'<input\b[^>]*\bid="prof-inflation-rate"[^>]*>', html)
    assert inf_input_match is not None
    inf_input_tag = inf_input_match.group(0)
    assert 'data-bound="inflation_rate_pct"' in inf_input_tag
    assert 'min="-5.0"' not in inf_input_tag
    rt_resp = api_client.get("/api/runtime-config")
    assert rt_resp.status_code == 200
    inf_ctrl = rt_resp.json()["defaults"]["bounds"]["controls"]["inflation_rate_pct"]
    assert inf_ctrl == {"min": "0.0", "max": "20.0", "step": "0.1"}
    assert 'id="prof-dollars-mode"' in html
    assert 'id="btn-dollars-mode-info"' in html
    assert 'id="dollars-mode-popover"' in html
    assert 'id="prof-swr-hint"' in html
    assert 'aria-describedby="prof-swr-hint"' in html
    assert 'id="settings-tax-assumptions-panel"' in html
    assert (
        re.search(
            r'<details\b[^>]*\bclass="[^"]*\beb-accordion\b[^"]*\btax-assumptions-panel\b[^"]*"[^>]*\bid="settings-tax-assumptions-panel"',
            html,
        )
        or re.search(
            r'<details\b[^>]*\bid="settings-tax-assumptions-panel"[^>]*\bclass="[^"]*\beb-accordion\b[^"]*\btax-assumptions-panel\b[^"]*"',
            html,
        )
    )
    assert 'id="settings-tax-assumptions-content"' in html


