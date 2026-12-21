"""
FastAPI TestClient tests for `/api/reports*` routes (`ebenezer/api_reports.py`).
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Dict

from fastapi.testclient import TestClient
import pytest

from ebenezer.database import (
    create_account,
    create_transaction,
    init_database,
    set_account_opening_setup,
)
from ebenezer.main import app


def _seed_sample_capital_gains_data(db_path: Path) -> Dict[str, int]:
    init_database(db_path=db_path)
    acct_tax = create_account(
        name="=SUM(1+1) Taxable Brokerage",
        account_type="taxable",
        db_path=db_path,
    )
    acct_roth = create_account(
        name="Roth IRA",
        account_type="roth",
        db_path=db_path,
    )
    tax_id = int(acct_tax["id"])
    roth_id = int(acct_roth["id"])

    create_transaction(
        account_id=tax_id,
        posted_date="2023-01-01",
        tx_type="opening_cash",
        payee="Opening Cash",
        amount=50000.0,
        category="opening",
        db_path=db_path,
    )
    create_transaction(
        account_id=tax_id,
        posted_date="2023-02-01",
        tx_type="buy",
        payee="Buy VTI Lot 1",
        amount=-1000.0,
        category="investment",
        ticker="VTI",
        shares_delta=10.0,
        price_per_share=100.0,
        fee=0.0,
        db_path=db_path,
    )
    create_transaction(
        account_id=tax_id,
        posted_date="2025-05-01",
        tx_type="sell",
        payee="Sell VTI",
        amount=1500.0,
        category="investment",
        ticker="VTI",
        shares_delta=-10.0,
        price_per_share=150.0,
        fee=0.0,
        db_path=db_path,
    )

    set_account_opening_setup(
        roth_id,
        as_of_date="2024-01-02",
        opening_cash_balance=500.0,
        opening_positions=[{"ticker": "QQQ", "shares": 5.0, "price_per_share": 400.0}],
        db_path=db_path,
    )
    create_transaction(
        account_id=roth_id,
        posted_date="2025-06-01",
        tx_type="sell",
        payee="Sell QQQ",
        amount=2250.0,
        category="investment",
        ticker="QQQ",
        shares_delta=-5.0,
        price_per_share=450.0,
        fee=0.0,
        db_path=db_path,
    )
    return {"tax_id": tax_id, "roth_id": roth_id}


def test_list_reports_run_and_csv_export(empty_db_path: Path) -> None:
    ids = _seed_sample_capital_gains_data(empty_db_path)
    client = TestClient(app)

    resp = client.get("/api/reports")
    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    catalog = resp.json()
    assert catalog["hidden_reports"] == []
    assert isinstance(catalog["accounts"], list) and len(catalog["accounts"]) == 2
    assert "discovery_errors" not in catalog
    assert "ai_prompt_template" not in catalog

    assert [r["report_id"] for r in catalog["reports"]] == [
        "spending_by_category",
        "cash_flow_by_period",
        "payee_summary",
        "tax_deductions_and_contributions",
        "capital_gains",
    ]
    cg = next(r for r in catalog["reports"] if r["report_id"] == "capital_gains")
    assert "source" not in cg
    assert cg["default_display_mode"] == "table"
    assert cg["config_version"] is None
    yr_filter = next(f for f in cg["filters"] if f["key"] == "calendar_year")
    yr_values = [opt["value"] for opt in yr_filter["options"]]
    assert "all" in yr_values
    assert "2025" in yr_values
    assert "custom" in yr_values

    run1 = client.post(
        "/api/reports/capital_gains/run",
        json={"filters": {"calendar_year": "2025"}},
    )
    assert run1.status_code == 200
    assert run1.headers.get("cache-control") == "no-store"
    d1 = run1.json()
    assert len(d1["rows"]) == 1
    assert d1["totals"]["price_paid"] == pytest.approx(1000.0, abs=0.01)
    assert d1["totals"]["price_sold"] == pytest.approx(1500.0, abs=0.01)
    assert d1["totals"]["gain_loss"] == pytest.approx(500.0, abs=0.01)

    run2 = client.post(
        "/api/reports/capital_gains/run",
        json={"filters": {**d1["applied_filters"], "cost_basis_method": "average_cost"}},
    )
    assert run2.status_code == 200
    assert run2.json()["rows"][0]["holding_period"] == "Blended / N/A (Average Cost)"

    run_get = client.get(
        "/api/reports/capital_gains/run",
        params={
            "year": "2025",
            "account_ids": f"{ids['tax_id']},{ids['roth_id']}",
        },
    )
    assert run_get.status_code == 200
    dg = run_get.json()
    assert len(dg["rows"]) == 2
    assert len(dg["warnings"]) == 1
    assert dg["warnings"][0]["ticker"] == "QQQ"
    assert dg["totals"]["missing_basis_transaction_count"] == 1
    assert dg["totals"]["price_paid"] == pytest.approx(1000.0, abs=0.01)
    assert dg["totals"]["price_sold"] == pytest.approx(3750.0, abs=0.01)

    csv_resp = client.post(
        "/api/reports/capital_gains/export.csv",
        json={
            "filters": {
                "calendar_year": "2025",
                "account_ids": [ids["tax_id"], ids["roth_id"]],
            }
        },
    )
    assert csv_resp.status_code == 200
    assert csv_resp.headers.get("cache-control") == "no-store"
    assert "text/csv" in csv_resp.headers.get("content-type", "")
    assert (
        csv_resp.headers.get("content-disposition")
        == 'attachment; filename="capital_gains.csv"'
    )
    parsed_csv = list(csv.reader(io.StringIO(csv_resp.text)))
    vti_row = next(r for r in parsed_csv if len(r) > 3 and r[3] == "VTI")
    assert vti_row[1].startswith("'=SUM(1+1)")
    qqq_row = next(r for r in parsed_csv if len(r) > 3 and r[3] == "QQQ")
    assert qqq_row[7] == ""
    assert qqq_row[8] == "2250.00"
    assert qqq_row[9] == ""
    assert any(r[0] == "Grand Total" for r in parsed_csv)

    csv_get = client.get("/api/reports/capital_gains/export.csv?year=2025")
    assert csv_get.status_code == 200
    assert "VTI" in csv_get.text


def test_run_validation_errors_400_404_and_422(empty_db_path: Path) -> None:
    _seed_sample_capital_gains_data(empty_db_path)
    client = TestClient(app)

    nan_resp = client.post(
        "/api/reports/capital_gains/run",
        content='{"filters":{"threshold": NaN}}',
        headers={"Content-Type": "application/json"},
    )
    assert nan_resp.status_code == 422

    inf_resp = client.post(
        "/api/reports/capital_gains/run",
        content='{"filters":{"threshold": Infinity}}',
        headers={"Content-Type": "application/json"},
    )
    assert inf_resp.status_code == 422

    assert client.post("/api/reports/capital_gains/run", json={"filters": {"bogus_key": 1}}).status_code == 400
    assert (
        client.post(
            "/api/reports/capital_gains/run",
            json={"filters": {"calendar_year": "custom", "start_date": "2025-02-30"}},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/reports/capital_gains/run",
            json={
                "filters": {
                    "calendar_year": "custom",
                    "start_date": "2025-06-01",
                    "end_date": "2025-01-01",
                }
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/reports/capital_gains/run",
            json={"filters": {"cost_basis_method": "bogus_method"}},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/reports/capital_gains/run",
            json={"filters": {"account_ids": [999999]}},
        ).status_code
        == 400
    )
    assert client.post("/api/reports/unknown_report_id/run", json={"filters": {}}).status_code == 404
    assert client.post("/api/reports/Bad-Report-ID/run", json={"filters": {}}).status_code == 400
    assert client.get("/api/reports/capital_gains/run?account_ids=not_an_int").status_code == 400


def test_config_patch_409_conflict_and_hide_unhide(empty_db_path: Path) -> None:
    _seed_sample_capital_gains_data(empty_db_path)
    client = TestClient(app)

    r_stale_init = client.patch(
        "/api/reports/capital_gains/config",
        json={"default_display_mode": "both", "expected_version": 1},
    )
    assert r_stale_init.status_code == 409

    r_bad_chart = client.patch(
        "/api/reports/capital_gains/config",
        json={"default_chart_type": "line"},
    )
    assert r_bad_chart.status_code == 400

    r_create = client.patch(
        "/api/reports/capital_gains/config",
        json={
            "default_display_mode": "both",
            "default_chart_type": "stacked_bar",
            "saved_filters": {"calendar_year": "2025", "cost_basis_method": "specific_id_lifo"},
            "expected_version": None,
        },
    )
    assert r_create.status_code == 200
    cfg1 = r_create.json()
    assert cfg1["version"] == 1
    assert cfg1["default_display_mode"] == "both"
    assert cfg1["default_chart_type"] == "stacked_bar"
    assert cfg1["saved_filters"] == {
        "calendar_year": "2025",
        "cost_basis_method": "specific_id_lifo",
    }
    assert isinstance(cfg1["state_revision"], int)

    cg_meta = next(
        r for r in client.get("/api/reports").json()["reports"] if r["report_id"] == "capital_gains"
    )
    assert cg_meta["config_version"] == 1
    assert cg_meta["default_display_mode"] == "both"
    assert cg_meta["saved_filters"]["calendar_year"] == "2025"

    get_saved = client.get("/api/reports/capital_gains/run")
    assert get_saved.status_code == 200
    assert get_saved.json()["applied_filters"]["cost_basis_method"] == "specific_id_lifo"

    r_hide_stale = client.post("/api/reports/capital_gains/hide", json={"expected_version": 99})
    assert r_hide_stale.status_code == 409

    r_hide = client.post("/api/reports/capital_gains/hide", json={"expected_version": 1})
    assert r_hide.status_code == 200
    assert r_hide.json()["is_hidden"] is True
    assert r_hide.json()["version"] == 2

    cat_after_hide = client.get("/api/reports").json()
    assert [r["report_id"] for r in cat_after_hide["reports"]] == [
        "spending_by_category",
        "cash_flow_by_period",
        "payee_summary",
        "tax_deductions_and_contributions",
    ]
    assert [r["report_id"] for r in cat_after_hide["hidden_reports"]] == ["capital_gains"]

    r_unhide = client.post("/api/reports/capital_gains/unhide", json={"expected_version": 2})
    assert r_unhide.status_code == 200
    assert r_unhide.json()["is_hidden"] is False
    assert r_unhide.json()["version"] == 3
