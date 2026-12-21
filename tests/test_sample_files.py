"""
File-driven sample & backup data: all 6 bundled household scenarios (`ebenezer/data/samples/*.json`)
and every test scenario (`tests/fixtures/samples/*.json`) are plain `ebenezer_backup_v1` files loaded
through `import_backup_dict()`. The application contains no hardcoded demo inputs.
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import date
import json
from pathlib import Path
import re

import pytest
from fastapi.testclient import TestClient

from sample_fixtures import (
    DEMO_DATA_FILE,
    SAMPLES_DIR,
    compute_raw_json_register_cash_flow_oracle,
    fixture_path,
    shift_sample_dates,
)
from ebenezer.config import (
    APP_VERSION,
    CALC_DEFAULT_CHANGE_CAP_LOWER,
    CALC_DEFAULT_CHANGE_CAP_UPPER,
    CALC_DEFAULT_SWR_ADJUSTMENT,
    CALC_DEFAULT_WITHDRAWAL_FLOOR,
    RETIREMENT_SPEND_MODE_PLANNED_BUDGET,
    DecumulationKeys,
    parse_semver,
)
from ebenezer.database import export_backup_dict, import_backup_dict, update_user_profile
from ebenezer.finance.tax_engine import adjust_ss_benefit_for_claim_age
from ebenezer.main import app
from ebenezer.market_data import ensure_market_data_seeded
from ebenezer.snapshot_sync import build_complete_dashboard_payload

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_DEMO_AGE_DAYS = 60

BUNDLED_SAMPLE_NAMES = [
    "starter_debt_paydown",
    "demo_data",
    "pre_retirement_catchup",
    "early_retiree_aca_bridge",
    "medicare_conversion_window",
    "rmd_and_inherited_ira",
]

EXPECTED_BUNDLED_STAGES = {
    "starter_debt_paydown": 1,
    "demo_data": 1,
    "pre_retirement_catchup": 2,
    "early_retiree_aca_bridge": 3,
    "medicare_conversion_window": 4,
    "rmd_and_inherited_ira": 5,
}

FIXTURE_NAMES = [
    "empty",
    "quick_start_no_import",
    "partial_import_4mo",
    "young_accumulator",
    "early_retiree",
    "rmd_age",
    *BUNDLED_SAMPLE_NAMES,
]

FORBIDDEN_PICKER_JARGON = (
    "telemetry",
    "lumpy",
    "statutory",
    "decumulation",
    "waterfall",
    "capex",
    "simple moving average",
    "research-grade",
    "regime",
    "deep-dive",
    "arbitrage",
)


def test_application_code_contains_no_hardcoded_demo_inputs():
    forbidden_names = [
        "Joint Operating Checking",
        "Joint Taxable Brokerage",
        "Apex Roofing",
        "Whole Foods",
        "Family HSA",
        "Backdoor Roth",
        "Starter & Debt Paydown",
        "Everyday Checking",
        "Rewards Visa Card",
        "Arthur Rollover IRA",
        "Inherited Parent Traditional IRA",
    ]
    assert not (REPO_ROOT / "ebenezer" / "static" / "js" / "app.js").exists()
    js_files = sorted(
        p for p in (REPO_ROOT / "ebenezer" / "static" / "js").rglob("*.js") if "vendor" not in p.parts
    )
    assert len(js_files) >= 6
    scanned = list((REPO_ROOT / "ebenezer").glob("*.py")) + list((REPO_ROOT / "ebenezer" / "finance").glob("*.py"))
    scanned += [*js_files, REPO_ROOT / "ebenezer" / "templates" / "index.html"]
    offenders = []
    for path in scanned:
        text = path.read_text(encoding="utf-8")
        for name in forbidden_names:
            if name in text:
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {name}")
        if "seed_defaults" in text or "_seed_default_financial_data" in text:
            offenders.append(f"{path.relative_to(REPO_ROOT)}: seed_defaults / _seed_default_financial_data")
    assert offenders == [], f"Hardcoded demo inputs found in application code: {offenders}"


@pytest.mark.parametrize("sample_name", BUNDLED_SAMPLE_NAMES)
def test_shipped_sample_files_are_fresh_and_carry_rich_clean_metadata(sample_name: str):
    sample_path = SAMPLES_DIR / f"{sample_name}.json"
    assert sample_path.is_file(), f"Missing bundled sample file {sample_path}"
    state = json.loads(sample_path.read_text(encoding="utf-8"))
    assert state["schema"] == "ebenezer_backup_v1"
    meta = state["meta"]
    ref = date.fromisoformat(meta["reference_date"])
    age_days = (date.today() - ref).days
    assert age_days <= MAX_DEMO_AGE_DAYS, (
        f"ebenezer/data/samples/{sample_name}.json is {age_days} days old (limit {MAX_DEMO_AGE_DAYS}); "
        "run `.venv/bin/python scripts/build_sample_fixtures.py samples` and commit the regenerated files."
    )
    newest_tx = max(t["posted_date"] for t in state["tables"]["transactions"])
    assert date.fromisoformat(newest_tx) <= date.today()

    assert meta["name"] == sample_name
    assert str(meta["display_name"]).startswith("Demo: ")
    assert len(str(meta["title"]).strip()) > 0
    assert len(str(meta["stage_badge"]).strip()) > 0
    assert len(str(meta["household_summary"]).strip()) > 0
    assert len(str(meta["net_worth_summary"]).strip()) > 0
    assert isinstance(meta["highlights"], list) and len(meta["highlights"]) >= 2
    assert isinstance(meta["sort_order"], int)

    # Stage badge must be strictly age-free (only `Stage N` digit allowed)
    stage_tail = str(meta["stage_badge"]).split("·", 1)[-1].strip()
    assert not re.search(r"\d", stage_tail), f"Stage badge must omit age digits: {meta['stage_badge']!r}"

    # Zero banned jargon or AI-cliché terms in user-facing picker metadata
    combined_meta = " ".join(
        [
            str(meta["display_name"]),
            str(meta["title"]),
            str(meta["stage_badge"]),
            str(meta["household_summary"]),
            str(meta["net_worth_summary"]),
            str(meta["description"]),
            *(str(h) for h in meta["highlights"]),
        ]
    ).lower()
    for term in FORBIDDEN_PICKER_JARGON:
        assert term not in combined_meta, f"Banned term {term!r} found in {sample_name} metadata"


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_every_sample_file_loads_and_builds_a_dashboard(name: str, sample_loader, empty_db_path: Path):
    raw_state = json.loads(fixture_path(name).read_text(encoding="utf-8"))
    raw_prof = raw_state["tables"]["user_profile"][0]
    expected_guardrails = {
        DecumulationKeys.SWR_ADJUSTMENT: CALC_DEFAULT_SWR_ADJUSTMENT,
        DecumulationKeys.CHANGE_CAP_UPPER: CALC_DEFAULT_CHANGE_CAP_UPPER,
        DecumulationKeys.CHANGE_CAP_LOWER: CALC_DEFAULT_CHANGE_CAP_LOWER,
        DecumulationKeys.WITHDRAWAL_FLOOR: CALC_DEFAULT_WITHDRAWAL_FLOOR,
    }
    for key, expected_val in expected_guardrails.items():
        assert raw_prof[key] == pytest.approx(expected_val)

    counts = sample_loader(name)
    payload = build_complete_dashboard_payload(db_path=empty_db_path)
    for key, expected_val in expected_guardrails.items():
        assert payload["user_profile"][key] == pytest.approx(expected_val)
    nw = payload["widgets"]["net_worth_buckets"]
    exported = export_backup_dict(db_path=empty_db_path)
    assert exported["schema"] == "ebenezer_backup_v1"

    assert counts["accounts"] == len(exported["tables"]["accounts"])
    assert len(exported["tables"]["portfolios"]) >= 1
    if name == "empty":
        assert counts["accounts"] == 0
        assert nw["total_net_worth"] == 0.0
    else:
        assert counts["accounts"] > 0
        assert len(payload["widgets"]["portfolio_vs_alternatives"]["tracked_portfolios"]) >= 1
        accounts_list = payload["widgets"]["account_registers"]["accounts"]
        acct_sum = sum(float(a["total_balance"]) for a in accounts_list)
        positions_plus_cash = sum(float(p["market_value"]) for p in nw["positions"]) + sum(
            float(a["cash_balance"]) for a in accounts_list
        )
        assert nw["total_net_worth"] == pytest.approx(acct_sum, abs=0.05)
        assert nw["total_net_worth"] == pytest.approx(positions_plus_cash, abs=0.05)

        taxable_bal = float(nw["taxable_bal"])
        taxable_basis_pct = float(nw["taxable_basis_pct"])
        if taxable_bal > 0.0:
            assert 0.0 <= taxable_basis_pct <= 100.0 + 1e-6

        # Verify split-row cent conservation when splits exist
        splits_by_tx = {}
        for sp in exported["tables"].get("transaction_splits", []):
            splits_by_tx.setdefault(int(sp["transaction_id"]), []).append(float(sp["amount"]))
        tx_by_id = {int(t["id"]): t for t in exported["tables"]["transactions"]}
        for tx_id, leg_amts in splits_by_tx.items():
            assert round(sum(leg_amts), 2) == round(float(tx_by_id[tx_id]["amount"]), 2)

        if name in EXPECTED_BUNDLED_STAGES:
            lc = payload["widgets"]["lifecycle_telemetry"]
            assert int(lc["stage_detection"]["active_stage"]) == EXPECTED_BUNDLED_STAGES[name]
            assert int(lc["stage_detection"]["auto_detected_stage"]) == EXPECTED_BUNDLED_STAGES[name]


def test_bundled_six_scenarios_domain_invariants(sample_loader, empty_db_path: Path):
    """Verifies each of the 6 bundled scenarios exercises its distinct financial, tax, and register mechanics."""
    # 1. starter_debt_paydown: negative net worth, liability breakdown, split paycheck w/ 401k leg, crimson over-cap dining
    sample_loader("starter_debt_paydown")
    p1 = build_complete_dashboard_payload(db_path=empty_db_path)
    nw1 = p1["widgets"]["net_worth_buckets"]
    cf1 = p1["widgets"]["cash_flow_run_rate"]
    assert nw1["total_net_worth"] < -10000.0
    assert nw1["liability_bal"] == pytest.approx(-30000.0, abs=1.0)
    dining_cat = next(c for c in cf1["category_summary"] if c["category_key"] == "dining")
    assert dining_cat["is_over_max"] is True
    assert float(dining_cat["over_max_12m_dollars"]) > 500.0
    exp1 = export_backup_dict(db_path=empty_db_path)
    assert len(exp1["tables"]["transaction_splits"]) >= 36
    assert any(sp.get("transfer_account_id") is not None for sp in exp1["tables"]["transaction_splits"])

    # 2. demo_data: ~$1.19M net worth, 2 Named Portfolios, Home other_asset + Mortgage loan, household_size=4
    sample_loader("demo_data")
    p2 = build_complete_dashboard_payload(db_path=empty_db_path)
    nw2 = p2["widgets"]["net_worth_buckets"]
    assert 1_100_000.0 <= float(nw2["total_net_worth"]) <= 1_300_000.0
    assert float(nw2["other_asset_bal"]) == pytest.approx(650_000.0, abs=1.0)
    assert float(nw2["liability_bal"]) == pytest.approx(-310_000.0, abs=1.0)
    assert len(p2["portfolios_comparison"]) == 2
    assert int(p2["user_profile"]["household_size"]) == 4

    # 3. pre_retirement_catchup: Stage 2, fixed nominal pension, employer plans, positive downsizing windfall
    sample_loader("pre_retirement_catchup")
    p3 = build_complete_dashboard_payload(db_path=empty_db_path)
    assert int(p3["widgets"]["lifecycle_telemetry"]["stage_detection"]["active_stage"]) == 2
    assert p3["user_profile"]["pension_has_cola"] is False
    assert float(p3["user_profile"]["pension_annual"]) > 0.0
    assert any(float(c["cost"]) > 100_000.0 for c in p3["widgets"]["capex_register"]["items"])
    assert p3["widgets"]["lifecycle_telemetry"]["accumulation_calculators"].get("swr_readiness_matrix") is not None

    # 4. early_retiree_aca_bridge: Stage 3, ~62% taxable basis, ACA §36B subsidy > 0, SEPP enabled
    sample_loader("early_retiree_aca_bridge")
    p4 = build_complete_dashboard_payload(db_path=empty_db_path)
    assert int(p4["widgets"]["lifecycle_telemetry"]["stage_detection"]["active_stage"]) == 3
    assert 58.0 <= float(p4["widgets"]["net_worth_buckets"]["taxable_basis_pct"]) <= 66.0
    assert p4["user_profile"]["enable_sepp"] is True
    yr0_row = p4["widgets"]["decumulation_tax_projection"]["trajectory"][0]
    assert float(yr0_row["aca_subsidy"]) > 0.0

    # 5. medicare_conversion_window: Stage 4, SSA §202 50% spousal top-up ($0 own PIA), spouse_plan_end_age=82 survivor shift
    sample_loader("medicare_conversion_window")
    p5 = build_complete_dashboard_payload(db_path=empty_db_path)
    assert int(p5["widgets"]["lifecycle_telemetry"]["stage_detection"]["active_stage"]) == 4
    assert float(p5["user_profile"]["spouse_ss_annual_fra"]) == 0.0
    assert float(p5["user_profile"]["ss_annual_fra"]) > 0.0
    assert int(p5["user_profile"]["spouse_plan_end_age"]) == 82
    traj5 = p5["widgets"]["decumulation_tax_projection"]["trajectory"]
    # Once both reach 67, total Social Security exceeds Robert's standalone benefit via 50% spousal top-up
    row_at_70 = next(r for r in traj5 if int(r["age"]) == 70)
    assert float(row_at_70["ss_income"]) > float(p5["user_profile"]["ss_annual_fra"]) * 1.35

    # 6. rmd_and_inherited_ira: Stage 5, per-owner RMDs + non-empty beneficiary_account_schedules + YTD rmd withdrawals
    sample_loader("rmd_and_inherited_ira")
    p6 = build_complete_dashboard_payload(db_path=empty_db_path)
    assert int(p6["widgets"]["lifecycle_telemetry"]["stage_detection"]["active_stage"]) == 5
    dec6 = p6["widgets"]["decumulation_tax_projection"]
    assert len(dec6["beneficiary_account_schedules"]) == 1
    assert float(dec6["trajectory"][0]["forced_rmd"]) > 0.0
    cf6 = p6["widgets"]["cash_flow_run_rate"]
    assert float(cf6["person_1_rmd_withdrawn_ytd"]) == pytest.approx(18000.0, abs=1.0)
    assert float(cf6["person_1_qcd_ytd"]) == pytest.approx(6000.0, abs=1.0)
    assert float(cf6["beneficiary_rmd_withdrawn_ytd"]) == pytest.approx(12000.0, abs=1.0)
    assert any(it.get("funding_source") == "qcd" for it in p6["widgets"]["capex_register"]["items"])


def test_shift_sample_dates_shifts_beneficiary_ira_years():
    raw = json.loads((SAMPLES_DIR / "rmd_and_inherited_ira.json").read_text(encoding="utf-8"))
    inh_before = next(a for a in raw["tables"]["accounts"] if a.get("is_inherited"))
    orig_final = int(inh_before["inherited_final_year"])
    orig_death = int(inh_before["inherited_death_year"])
    ref_dt = date.fromisoformat(raw["meta"]["reference_date"])
    future_dt = date(ref_dt.year + 3, ref_dt.month, min(ref_dt.day, 28))

    shifted = shift_sample_dates(json.loads(json.dumps(raw)), today=future_dt)
    inh_after = next(a for a in shifted["tables"]["accounts"] if a.get("is_inherited"))
    assert int(inh_after["inherited_final_year"]) == orig_final + 3
    assert int(inh_after["inherited_death_year"]) == orig_death + 3


def test_new_database_starts_empty(empty_db_path: Path):
    state = export_backup_dict(db_path=empty_db_path)
    assert state["schema"] == "ebenezer_backup_v1"
    assert "holdings" not in state["tables"]
    assert "portfolios" in state["tables"]
    assert len(state["tables"]["portfolios"]) == 1
    assert state["tables"]["portfolios"][0]["id"] == "primary"
    assert state["tables"]["accounts"] == []
    assert state["tables"]["transactions"] == []
    assert state["tables"]["capex_items"] == []


def test_fixture_loader_shifts_dates_to_today(sample_loader, empty_db_path: Path):
    sample_loader("early_retiree")
    txs = export_backup_dict(db_path=empty_db_path)["tables"]["transactions"]
    newest = max(date.fromisoformat(t["posted_date"]) for t in txs)
    assert 0 <= (date.today() - newest).days <= 31


def test_sample_endpoints_serve_all_six_scenarios_sorted_by_sort_order(api_client: TestClient):
    listing = api_client.get("/api/samples").json()["samples"]
    assert [s["name"] for s in listing] == BUNDLED_SAMPLE_NAMES
    assert [s["sort_order"] for s in listing] == [1, 2, 3, 4, 5, 6]
    for item in listing:
        assert item["display_name"].startswith("Demo: ")
        assert item["title"]
        assert item["stage_badge"].startswith("Stage ")
        assert item["household_summary"]
        assert item["net_worth_summary"]
        assert len(item["highlights"]) >= 2

    served = api_client.get("/api/samples/demo_data").json()
    assert served == json.loads(DEMO_DATA_FILE.read_text(encoding="utf-8"))

    served_inh = api_client.get("/api/samples/rmd_and_inherited_ira").json()
    assert served_inh == json.loads((SAMPLES_DIR / "rmd_and_inherited_ira.json").read_text(encoding="utf-8"))

    assert api_client.get("/api/samples/does_not_exist").status_code == 404
    assert api_client.get("/api/samples/..%2Fconfig").status_code == 404


def test_loading_sample_through_import_api_matches_fixture_loader(empty_db_path: Path):
    with TestClient(app) as client:
        assert client.get("/api/accounts").json() == []
        sample = client.get("/api/samples/demo_data").json()
        resp = client.post("/api/backup/import", json=sample)
        assert resp.status_code == 200
        ensure_market_data_seeded(db_path=empty_db_path)
        accounts = client.get("/api/accounts").json()
    assert len(accounts) == len(sample["tables"]["accounts"])
    assert re.search(r"Checking", accounts[0]["name"])


def test_single_local_mode_serves_samples_and_rejects_removed_legacy_routes(empty_db_path: Path):
    with TestClient(app) as client:
        assert client.get("/api/samples").status_code == 200
        assert client.get("/api/samples/demo_data").status_code == 200
        assert client.get("/api/backup/export").status_code == 200
        assert client.get("/api/accounts").status_code == 200
        assert client.get("/api/households/samples").status_code == 404
        assert client.get("/api/household/export").status_code == 404
        assert client.post("/api/household/import", json={}).status_code == 404
        assert client.post("/api/vault/signin", json={}).status_code == 404
        assert client.post("/api/vault/signup", json={}).status_code == 404

    with pytest.raises(ValueError, match="ebenezer_backup_v1"):
        import_backup_dict(
            {"schema": "ebenezer_household_state_v1", "tables": {"accounts": [], "transactions": []}},
            db_path=empty_db_path,
        )


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_all_twelve_scenarios_raw_json_accounting_oracle_parity(
    name: str, sample_loader, empty_db_path: Path
):
    """
    Independent Raw-JSON Accounting Oracle across all 12 sample & fixture scenarios:
    reads ONLY raw JSON tables (`accounts`, `transactions`, `transaction_splits`, `capex_items`,
    `category_rules`, `user_profile`) and verifies exact parity against `build_complete_dashboard_payload()`
    without calling any `database.py` cash-flow helpers.
    """
    today = eastern_today()

    raw_unshifted = json.loads(fixture_path(name).read_text(encoding="utf-8"))
    sample_semver = parse_semver(str(raw_unshifted.get("app_version") or ""))
    assert (0, 10, 0) <= sample_semver <= parse_semver(APP_VERSION)
    raw_prof_0 = raw_unshifted["tables"]["user_profile"][0]
    for dropped_col in (
        "spend_mode",
        "manual_annual_spend",
        "annual_income",
        "spouse_annual_income",
        "annual_retirement_contrib",
        "employer_plan_bal",
        "spouse_employer_plan_bal",
        "birth_date",
        "spouse_birth_date",
        "age",
        "spouse_age",
    ):
        assert dropped_col not in raw_prof_0, f"Dropped column {dropped_col!r} leaked into {name}.json"

    shifted = shift_sample_dates(json.loads(json.dumps(raw_unshifted)), today=today)
    tables = shifted["tables"]
    prof_row = tables["user_profile"][0]

    sample_loader(name)
    payload = build_complete_dashboard_payload(db_path=empty_db_path)
    nw = payload["widgets"]["net_worth_buckets"]
    cf = payload["widgets"]["cash_flow_run_rate"]
    inflow_bk = cf["inflow_breakdown"]
    lc = payload["widgets"]["lifecycle_telemetry"]
    decum = payload["widgets"]["decumulation_tax_projection"]

    if name == "empty":
        assert cf["cash_flow_source"] == "empty"
        assert float(nw["total_net_worth"]) == 0.0
        assert float(inflow_bk["earned_income"]) == 0.0
        assert float(inflow_bk["ss_and_pension_income"]) == 0.0
        assert float(inflow_bk["taxable_yield_income"]) == 0.0
        assert float(inflow_bk["external_retirement_contributions_12m"]) == 0.0
        assert float(cf["core_annual_spend"]) == 0.0
        assert float(cf["annual_savings"]) == 0.0
        assert float(payload["user_profile"]["ss_annual_fra"]) == 0.0
        assert float(payload["user_profile"]["spouse_ss_annual_fra"]) == 0.0
        assert lc["accumulation_calculators"]["swr_readiness_matrix"]["is_unfunded"] is True
        assert float(lc["accumulation_calculators"]["swr_readiness_matrix"]["basis_wealth"]) == 0.0
        assert lc["all_stages"]["4"]["ss_claim_matrix"]["is_unconfigured"] is True
        for r_empty in decum["trajectory"][:2]:
            assert float(r_empty["total_bal"]) == 0.0
            assert float(r_empty["target_spend"]) == 0.0
            assert float(r_empty["ss_income"]) == 0.0
        return

    if name == "quick_start_no_import":
        start_pay = float(prof_row["starting_net_pay_annual"])
        start_trad = float(prof_row["starting_trad_contrib_annual"])
        start_roth = float(prof_row["starting_roth_hsa_contrib_annual"])
        start_spend = float(prof_row["starting_spending_annual"])
        ss_fra = float(prof_row["ss_annual_fra"])
        ss_claim = int(prof_row["ss_claim_age"])

        assert cf["cash_flow_source"] == "starting_estimates"
        assert float(cf["register_history_months"]) == 0.0
        assert cf["bootstrap_eligible"] is True
        assert float(inflow_bk["earned_income"]) == pytest.approx(start_pay, abs=0.02)
        assert float(inflow_bk["external_retirement_contributions_12m"]) == pytest.approx(
            start_trad + start_roth, abs=0.02
        )
        assert float(cf["core_annual_spend"]) == pytest.approx(start_spend, abs=0.02)
        assert float(inflow_bk["ss_and_pension_income"]) == 0.0
        expected_savings = start_pay + start_trad + start_roth - start_spend
        assert float(cf["annual_savings"]) == pytest.approx(expected_savings, abs=0.02)

        yr0 = decum["trajectory"][0]
        assert float(yr0["target_spend"]) == pytest.approx(start_spend, abs=0.02)
        ret_age = int(prof_row["retirement_age"])
        ret_yr1 = next(r for r in decum["trajectory"] if int(r["age"]) == ret_age)
        assert float(ret_yr1["target_spend"]) == pytest.approx(start_spend, abs=0.05)
        ss_row = next(r for r in decum["trajectory"] if int(r["age"]) == ss_claim)
        expected_ss = adjust_ss_benefit_for_claim_age(ss_fra / 12.0, claim_age=ss_claim) * 12.0
        assert float(ss_row["ss_income"]) == pytest.approx(expected_ss, abs=0.05)
        return

    # Pure-register scenarios (`partial_import_4mo` + all 9 12-month scenarios)
    cf_oracle = compute_raw_json_register_cash_flow_oracle(tables, today=today)
    cf_dates = cf_oracle["cf_dates"]
    assert cf_dates, f"Expected non-opening cash-flow rows in {name}"
    span_days = int(cf_oracle["span_days"])
    if name == "partial_import_4mo":
        assert cf["cash_flow_source"] == "register_annualized"
        assert 90 <= span_days < 350
        scale = 365.25 / span_days
    else:
        assert cf["cash_flow_source"] == "register_12m"
        assert span_days >= 350
        scale = 1.0

    oracle_earned = float(cf_oracle["earned_unscaled"])
    oracle_ss_pen = float(cf_oracle["ss_pen_unscaled"])
    oracle_yield = float(cf_oracle["yield_unscaled"])
    oracle_trad_p1 = float(cf_oracle["trad_p1_unscaled"])
    oracle_trad_p2 = float(cf_oracle["trad_p2_unscaled"])
    oracle_roth_p1 = float(cf_oracle["roth_p1_unscaled"])
    oracle_roth_p2 = float(cf_oracle["roth_p2_unscaled"])
    oracle_core_unscaled = float(cf_oracle["core_spend_unscaled"])

    assert float(inflow_bk["earned_income"]) == pytest.approx(oracle_earned * scale, rel=1e-4, abs=0.05)
    assert float(cf["auto_trad_contrib_p1_12m"]) == pytest.approx(oracle_trad_p1 * scale, rel=1e-4, abs=0.05)
    assert float(cf["auto_trad_contrib_p2_12m"]) == pytest.approx(oracle_trad_p2 * scale, rel=1e-4, abs=0.05)
    assert float(cf["auto_roth_hsa_contrib_p1_12m"]) == pytest.approx(oracle_roth_p1 * scale, rel=1e-4, abs=0.05)
    assert float(cf["auto_roth_hsa_contrib_p2_12m"]) == pytest.approx(oracle_roth_p2 * scale, rel=1e-4, abs=0.05)
    assert float(inflow_bk["ss_and_pension_income"]) == pytest.approx(oracle_ss_pen * scale, rel=1e-4, abs=0.05)
    assert float(inflow_bk["taxable_yield_income"]) == pytest.approx(oracle_yield * scale, rel=1e-4, abs=0.05)
    assert float(cf["core_annual_spend"]) == pytest.approx(oracle_core_unscaled * scale, rel=1e-4, abs=0.05)

    is_ret_plan = bool(prof_row["is_retired"]) and (
        not bool(prof_row["has_partner"]) or bool(prof_row["spouse_is_retired"])
    )
    expected_ext_contrib = (
        0.0
        if is_ret_plan
        else (oracle_trad_p1 + oracle_trad_p2 + oracle_roth_p1 + oracle_roth_p2) * scale
    )
    assert float(inflow_bk["external_retirement_contributions_12m"]) == pytest.approx(
        expected_ext_contrib, rel=1e-4, abs=0.05
    )

    if str(prof_row.get("retirement_spend_mode")) == RETIREMENT_SPEND_MODE_PLANNED_BUDGET and is_ret_plan:
        assert float(decum["trajectory"][0]["target_spend"]) == pytest.approx(
            float(prof_row["planned_retirement_spend"]), abs=0.05
        )

    # On a 12-month scenario, mutating starting_* to 999,999.0 must have $0.00 effect on Overview & Projections
    if name == "demo_data":
        update_user_profile(
            {
                "starting_net_pay_annual": 999999.0,
                "starting_trad_contrib_annual": 999999.0,
                "starting_roth_hsa_contrib_annual": 999999.0,
                "starting_spending_annual": 999999.0,
            },
            db_path=empty_db_path,
        )
        payload_mut = build_complete_dashboard_payload(db_path=empty_db_path)
        cf_mut = payload_mut["widgets"]["cash_flow_run_rate"]
        dec_mut = payload_mut["widgets"]["decumulation_tax_projection"]
        assert cf_mut["cash_flow_source"] == "register_12m"
        assert cf_mut["inflow_breakdown"]["earned_income"] == pytest.approx(
            inflow_bk["earned_income"], abs=0.01
        )
        assert cf_mut["inflow_breakdown"]["external_retirement_contributions_12m"] == pytest.approx(
            inflow_bk["external_retirement_contributions_12m"], abs=0.01
        )
        assert cf_mut["core_annual_spend"] == pytest.approx(cf["core_annual_spend"], abs=0.01)
        assert cf_mut["annual_savings"] == pytest.approx(cf["annual_savings"], abs=0.01)
        assert dec_mut["summary"]["terminal_wealth_optimal"] == pytest.approx(
            decum["summary"]["terminal_wealth_optimal"], abs=0.01
        )
