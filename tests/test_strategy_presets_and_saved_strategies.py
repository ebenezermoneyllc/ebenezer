"""
Issue #20 Verification Tests:
1. Hermetic EOD data bundle (`RSP`, `IAU`, `XLV`, `UUP`, `PDBC`, `XLK`, `IEF`, `SHY`, `XLI`, `SLYV`)
   and `ticker_metadata.json` coverage.
2. Standardized `Portfolio Name (Style)` presets in `STRATEGY_PRESETS` (Classic 60/40 Buy & Hold,
   50/200-Day MA, and Multi-Moving Average alongside Boglehead 3-Fund, All-Weather, and Golden
   Butterfly—excluding Bondless Balanced presets).
3. Multi-strategy storage (`saved_strategies`) SQLite migration, atomic CRUD endpoints,
   monotonic `state_revision` increments, export/import roundtrip, and WAL thread safety.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from ebenezer.config import (
    ASSET_CLASS_BOND,
    ASSET_CLASS_STOCK,
    MODEL_PORTFOLIOS,
)
from ebenezer.database import (
    create_saved_strategy,
    delete_saved_strategy,
    export_backup_dict,
    get_system_state,
    import_backup_dict,
    list_saved_strategies,
)
from ebenezer.finance.portfolio_engine import (
    evaluate_portfolio_vs_alternatives,
)
from tests.eod_test_fixture import load_offline_eod_fixture
from ebenezer.finance.strategy_config import build_model_portfolio_presets
from ebenezer.main import app
from ebenezer.market_data import load_aligned_price_matrix
from ebenezer.snapshot_sync import build_complete_dashboard_payload
from ebenezer.ticker_metadata import BUNDLED_METADATA_PATH, infer_ticker_asset_class


def test_hermetic_eod_bundle_and_metadata_cover_all_preset_tickers(tmp_db_path: Path):
    dataset = load_offline_eod_fixture()
    required_tickers = {
        "RSP",
        "IAU",
        "XLV",
        "UUP",
        "PDBC",
        "XLK",
        "IEF",
        "SHY",
        "XLI",
        "SLYV",
    }
    assert required_tickers.issubset(set(dataset["tickers"].keys()))

    for sym in sorted(required_tickers):
        bars = dataset["tickers"][sym]
        assert len(bars) >= 3000, f"Expected full history for {sym}, got {len(bars)}"
        dates = [row[0] for row in bars]
        assert dates == sorted(dates)
        assert len(dates) == len(set(dates))
        prices = np.array([[row[1], row[2], row[3]] for row in bars], dtype=float)
        assert np.all(np.isfinite(prices)) and np.all(prices > 0.0)

    metadata = json.loads(BUNDLED_METADATA_PATH.read_text(encoding="utf-8"))
    for sym in ("RSP", "IAU", "XLV", "UUP", "PDBC", "XLK", "SLYV"):
        assert sym in metadata
        entry = metadata[sym]
        assert entry["name"]
        assert entry["class"]
        assert isinstance(entry["vol"], (int, float))

    assert infer_ticker_asset_class("IEF") == ASSET_CLASS_BOND
    assert infer_ticker_asset_class("SHY") == ASSET_CLASS_BOND
    assert infer_ticker_asset_class("SLYV") == ASSET_CLASS_STOCK
    assert infer_ticker_asset_class("RSP") == ASSET_CLASS_STOCK

    dates, close_map, _, _, meta = load_aligned_price_matrix(
        ["RSP", "XLV", "XLK", "IAU", "PDBC", "UUP"],
        db_path=tmp_db_path,
    )
    assert meta["limiting_ticker"] == "PDBC"
    assert dates[0] == "2014-11-07"
    assert len(close_map["RSP"]) == len(dates)


def test_standardized_presets_structure_and_offline_evaluation(tmp_db_path: Path):
    assert list(MODEL_PORTFOLIOS.keys()) == [
        "sp500_buy_hold",
        "classic_60_40",
        "boglehead_3_fund",
        "permanent_portfolio",
    ]
    presets_by_id = build_model_portfolio_presets()
    expected_labels = {
        "sp500_bh": "S&P 500 (Buy & Hold)",
        "classic_60_40_bh": "Classic 60/40 (Buy & Hold)",
        "ma_50_200_60_40": "Classic 60/40 (50/200-Day MA)",
        "trend_60_40_mma": "Classic 60/40 (Multi-Moving Average)",
        "boglehead_3fund_bh": "Boglehead 3-Fund (Buy & Hold)",
        "boglehead_3fund_mma": "Boglehead 3-Fund (Multi-Moving Average)",
        "permanent_portfolio_bh": "Permanent Portfolio (Buy & Hold)",
        "permanent_portfolio_mma": "Permanent Portfolio (Multi-Moving Average)",
    }
    assert "bondless_balanced_rsp_mma" not in presets_by_id
    assert "all_weather_mma" not in presets_by_id
    assert "golden_butterfly_mma" not in presets_by_id
    assert set(presets_by_id.keys()) == set(expected_labels.keys())

    for pid, expected_label in expected_labels.items():
        preset = presets_by_id[pid]
        assert preset["id"] == pid
        assert preset["label"] == expected_label
        total_w = sum(float(s["target_weight_pct"]) for s in preset["sleeves"])
        assert total_w == pytest.approx(100.0, abs=1e-6)

    assert all(s["trend_rule"] == "none" for s in presets_by_id["classic_60_40_bh"]["sleeves"])
    assert all(s["trend_rule"] == "none" for s in presets_by_id["boglehead_3fund_bh"]["sleeves"])
    # Permanent Portfolio MMA keeps Gold (IAU) and T-Bills (BIL) Buy & Hold
    perm_mma_rules = {s["ticker"]: s["trend_rule"] for s in presets_by_id["permanent_portfolio_mma"]["sleeves"]}
    assert perm_mma_rules == {"SPY": "MMA", "TLT": "MMA", "IAU": "none", "BIL": "none"}

    with TestClient(app) as client:
        for pid, preset in presets_by_id.items():
            put_resp = client.put("/api/portfolio/strategy", json={"sleeves": preset["sleeves"]})
            assert put_resp.status_code == 200, f"Preset {pid} failed save: {put_resp.text}"

            res = evaluate_portfolio_vs_alternatives(
                target_sleeves=preset["sleeves"],
                initial_balance=1_000_000.0,
                annual_cash_flow=-40_000.0,
                horizon_years=20,
                mc_runs=30,
                db_path=tmp_db_path,
            )
            target_row = res["portfolios"][0]
            assert target_row["name"] == "Your Target Strategy"
            for metric in (
                "cagr",
                "volatility_sigma",
                "max_drawdown",
                "sharpe_ratio",
                "sortino_ratio",
                "time_in_market",
            ):
                assert np.isfinite(float(target_row[metric]))
            assert res["sample_basis_badge"]["sample_years"] > 9.0


def test_saved_strategies_api_crud_validation_and_concurrency(tmp_db_path: Path):
    with TestClient(app) as client:
        rev_0 = client.get("/api/state/revision").json()["state_revision"]
        assert client.get("/api/saved-strategies").json() == {"strategies": []}

        pp_sleeves = build_model_portfolio_presets()["permanent_portfolio_mma"]["sleeves"]
        create_resp = client.post(
            "/api/saved-strategies",
            json={"name": "  Retirement Permanent Portfolio  ", "sleeves": pp_sleeves},
        )
        assert create_resp.status_code == 200
        created = create_resp.json()
        assert created["name"] == "Retirement Permanent Portfolio"
        assert len(created["sleeves"]) == 4
        assert created["id"]

        rev_1 = client.get("/api/state/revision").json()["state_revision"]
        assert rev_1 > rev_0

        # Case-insensitive duplicate name rejected with HTTP 400
        dup_resp = client.post(
            "/api/saved-strategies",
            json={"name": "retirement permanent portfolio", "sleeves": pp_sleeves},
        )
        assert dup_resp.status_code == 400

        # Invalid weight sum rejected with HTTP 400
        bad_w_resp = client.post(
            "/api/saved-strategies",
            json={
                "name": "Bad Weights",
                "sleeves": [{"ticker": "SPY", "target_weight_pct": 70.0, "trend_rule": "none"}],
            },
        )
        assert bad_w_resp.status_code == 400

        # Unknown offline ticker rejected with HTTP 400
        bad_sym_resp = client.post(
            "/api/saved-strategies",
            json={
                "name": "Bad Ticker",
                "sleeves": [{"ticker": "ZZZZ_BAD", "target_weight_pct": 100.0, "trend_rule": "none"}],
            },
        )
        assert bad_sym_resp.status_code == 400

        listed = client.get("/api/saved-strategies").json()["strategies"]
        assert len(listed) == 1
        assert listed[0]["id"] == created["id"]

        # Dashboard payload exposes saved_strategies cleanly
        dash = build_complete_dashboard_payload(db_path=tmp_db_path)
        assert len(dash["saved_strategies"]) == 1
        assert len(dash["widgets"]["portfolio_vs_alternatives"]["saved_strategies"]) == 1

        # Lossless export/import roundtrip preserves saved_strategies
        exported = export_backup_dict(db_path=tmp_db_path)
        assert len(exported["tables"]["saved_strategies"]) == 1

        del_missing = client.delete("/api/saved-strategies/non-existent-id")
        assert del_missing.status_code == 404

        del_ok = client.delete(f"/api/saved-strategies/{created['id']}")
        assert del_ok.status_code == 200
        assert del_ok.json() == {"deleted": True, "id": created["id"]}
        rev_2 = client.get("/api/state/revision").json()["state_revision"]
        assert rev_2 > rev_1
        assert client.get("/api/saved-strategies").json() == {"strategies": []}

        # Re-importing exported backup restores saved_strategies
        import_backup_dict(exported, db_path=tmp_db_path)
        assert len(list_saved_strategies(db_path=tmp_db_path)) == 1

        # Moneydance JSON import preserves existing saved_strategies
        md_payload = {
            "all_items": [
                {"obj_type": "curr", "id": "USD", "currid": "USD", "type": "c", "dec": "2", "isbase": "y", "rrate": "1.0"},
                {"obj_type": "acct", "id": "root", "type": "r", "name": "Root", "currid": "USD"},
                {"obj_type": "acct", "id": "chk1", "type": "b", "parentid": "root", "name": "Checking", "currid": "USD", "sbal": "100000"},
            ]
        }
        import_backup_dict(md_payload, db_path=tmp_db_path, selected_account_ids=["chk1"])
        assert len(list_saved_strategies(db_path=tmp_db_path)) == 1

    # Multi-threaded WAL write stress for saved_strategies
    rev_before = get_system_state(db_path=tmp_db_path)["state_revision"]

    def _worker(idx: int) -> str:
        item = create_saved_strategy(
            name=f"Concurrent Strat {idx}",
            sleeves=[{"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "none"}, {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"}],
            db_path=tmp_db_path,
        )
        return item["id"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        created_ids = list(pool.map(_worker, range(6)))

    assert len(created_ids) == 6
    assert len(list_saved_strategies(db_path=tmp_db_path)) == 7
    rev_after = get_system_state(db_path=tmp_db_path)["state_revision"]
    assert rev_after >= rev_before + 6

    for sid in created_ids:
        assert delete_saved_strategy(sid, db_path=tmp_db_path) is True
