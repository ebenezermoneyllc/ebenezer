"""
Reflection-based Pydantic v2 fuzzing, P2-10 dead-code removal, FastAPI HTTP 422
integration checks, inflation_rate [0.0, 0.20] boundary enforcement, and
BacktestMetrics.profit_factor Inf->None sanitization tests.
"""

import ast
from datetime import date
from decimal import Decimal
import inspect
import json
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Tuple, Type, Union, get_args, get_origin

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
import pytest

import ebenezer.models as wc_models
from ebenezer.finance.core import calculate_backtest_metrics, calculate_profit_factor
from ebenezer.models import BacktestMetrics, TradeLogEntry, TradeType, UserProfileResponse


# ---------------------------------------------------------------------------
# 1. P2-10 Dead Code & Alias Removal Checks
# ---------------------------------------------------------------------------


def test_p2_10_dead_models_aliases_and_pandas_removed():
    """Verifies dead symbols and unused pandas import were pruned from ebenezer.models."""
    assert not hasattr(wc_models, "BacktestResultSummary")
    assert not hasattr(wc_models, "UserProfileUpdate")
    assert not hasattr(wc_models, "SimpleFINImportRequest")
    assert not hasattr(TradeLogEntry, "get_ledger_events")

    models_path = Path(wc_models.__file__).resolve()
    tree = ast.parse(models_path.read_text(encoding="utf-8"))
    imported_names: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_names.append(node.module)
    assert "pandas" not in imported_names


# ---------------------------------------------------------------------------
# 2. Reflection Introspector Across All BaseModel Classes in ebenezer.models
# ---------------------------------------------------------------------------


def _unwrap_annotated(tp: Any) -> Any:
    while get_origin(tp) is Annotated:
        tp = get_args(tp)[0]
    return tp


def _is_numeric_leaf(tp: Any) -> bool:
    tp = _unwrap_annotated(tp)
    if tp in (int, float):
        return True
    if get_origin(tp) is Literal:
        args = get_args(tp)
        return any(isinstance(a, (int, float)) and not isinstance(a, bool) for a in args)
    return False


def _find_numeric_paths(annotation: Any, prefix: Tuple[Any, ...] = ()) -> List[Tuple[Tuple[Any, ...], Any]]:
    """Recursively discovers every reachable numeric leaf path inside a type annotation."""
    tp = _unwrap_annotated(annotation)
    if _is_numeric_leaf(tp):
        return [(prefix, tp)]

    origin = get_origin(tp)
    if origin is Union:
        paths: List[Tuple[Tuple[Any, ...], Any]] = []
        non_none = [a for a in get_args(tp) if a is not type(None)]  # noqa: E721
        for branch in non_none:
            b_unwrapped = _unwrap_annotated(branch)
            if _is_numeric_leaf(b_unwrapped):
                paths.append((prefix, tp))
                break
            if isinstance(b_unwrapped, type) and issubclass(b_unwrapped, BaseModel):
                paths.extend(_model_numeric_paths(b_unwrapped, prefix))
            elif get_origin(b_unwrapped) in (list, dict):
                paths.extend(_find_numeric_paths(b_unwrapped, prefix))
        return paths

    if origin is list:
        (item_tp,) = get_args(tp)
        return _find_numeric_paths(item_tp, prefix + (0,))

    if origin is dict:
        _, val_tp = get_args(tp)
        return _find_numeric_paths(val_tp, prefix + ("__k__",))

    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return _model_numeric_paths(tp, prefix)

    return []


def _model_numeric_paths(
    model_cls: Type[BaseModel], prefix: Tuple[Any, ...] = ()
) -> List[Tuple[Tuple[Any, ...], Any]]:
    out: List[Tuple[Tuple[Any, ...], Any]] = []
    for fname, finfo in model_cls.model_fields.items():
        out.extend(_find_numeric_paths(finfo.annotation, prefix + (fname,)))
    return out


def _build_valid_payload(model_cls: Type[BaseModel]) -> Dict[str, Any]:
    """Constructs a minimal valid dict payload for any BaseModel in ebenezer.models."""
    name = model_cls.__name__
    if name == "StrategyParams":
        return {"strategy_id": "STRATEGY_EXCESS_RETURN_MMA"}
    if name == "EnsembleParams":
        return {
            "strategy_id": "STRATEGY_EXCESS_RETURN_MMA",
            "weight": 1.0,
            "params": _build_valid_payload(wc_models.StrategyParams),
        }
    if name == "TradeLogEntry":
        return {
            "ticker": "SPY",
            "trade_type": TradeType.COMPLETED,
            "open_date": "2025-01-02",
            "close_date": "2025-02-03",
            "open_price": 100.0,
            "close_price": 105.0,
            "ensemble_weight": 0.5,
            "exit_trigger_price": 95.0,
            "exit_trigger_pct": 0.05,
            "core_close_price": 105.0,
        }
    if name == "BacktestMetrics":
        return {"cagr": 8.0, "max_drawdown": -10.0}
    if name == "BacktestResult":
        return {
            "ticker": "SPY",
            "strategy_id": "STRATEGY_EXCESS_RETURN_MMA",
            "params": _build_valid_payload(wc_models.StrategyParams),
            "latest_signal": 1.0,
            "dates": ["2025-01-02"],
            "equity_curve": [1.0],
            "signals": [1],
            "indicators": {"ma": [[100.0]]},
            "trades": [_build_valid_payload(TradeLogEntry)],
            "metrics": _build_valid_payload(BacktestMetrics),
            "benchmark_metrics": _build_valid_payload(BacktestMetrics),
            "period_metrics": {"1Y": _build_valid_payload(BacktestMetrics)},
            "benchmark_period_metrics": {"1Y": _build_valid_payload(BacktestMetrics)},
        }
    if name == "AccountCreateRequest":
        return {"name": "Checking", "account_type": "checking"}
    if name == "AccountUpdateRequest":
        return {"name": "Checking"}
    if name == "PortfolioCreateRequest":
        return {"name": "Core"}
    if name == "PortfolioUpdateRequest":
        return {"name": "Core"}
    if name == "ReconcilePositionTarget":
        return {"ticker": "SPY", "target_shares": 10.0, "cost_basis_total": 1000.0}
    if name == "OpeningPositionTarget":
        return {"ticker": "SPY", "shares": 10.0, "cost_basis_total": 1000.0, "price_per_share": 100.0}
    if name == "AccountOpeningSetupRequest":
        return {
            "as_of_date": "2026-03-31",
            "opening_cash_balance": 5000.0,
            "opening_positions": [_build_valid_payload(wc_models.OpeningPositionTarget)],
        }
    if name == "ReconcilePairOverride":
        return {"user_tx_id": 1, "downloaded_tx_id": 2}
    if name == "ReconcileCategoryOverride":
        return {"downloaded_tx_id": 2, "category": "groceries"}
    if name == "AccountReconcilePreviewRequest":
        return {
            "target_positions": [_build_valid_payload(wc_models.ReconcilePositionTarget)],
            "pair_overrides": [_build_valid_payload(wc_models.ReconcilePairOverride)],
            "category_overrides": [_build_valid_payload(wc_models.ReconcileCategoryOverride)],
            "unpair_tx_ids": [1],
            "keep_pending_tx_ids": [2],
            "supersede_tx_ids": [3],
        }
    if name == "AccountReconcileRequest":
        return {
            "target_positions": [_build_valid_payload(wc_models.ReconcilePositionTarget)],
            "pair_overrides": [_build_valid_payload(wc_models.ReconcilePairOverride)],
            "category_overrides": [_build_valid_payload(wc_models.ReconcileCategoryOverride)],
            "unpair_tx_ids": [1],
            "keep_pending_tx_ids": [2],
            "supersede_tx_ids": [3],
        }
    if name == "TransactionRestoreRequest":
        return {}
    if name == "TransactionSplitItem":
        return {"amount": -25.0}
    if name == "TransactionCapexLinkSpec":
        return {"enabled": True, "name": "Roof", "recurrence_years": 20}
    if name == "TransactionCreateRequest":
        return {
            "account_id": 1,
            "posted_date": "2026-01-15",
            "amount": -50.0,
            "splits": [_build_valid_payload(wc_models.TransactionSplitItem)],
            "capex_link": _build_valid_payload(wc_models.TransactionCapexLinkSpec),
        }
    if name == "TransactionUpdateRequest":
        return {
            "splits": [_build_valid_payload(wc_models.TransactionSplitItem)],
            "capex_link": _build_valid_payload(wc_models.TransactionCapexLinkSpec),
        }
    if name == "TransactionBulkUpdateRequest":
        return {"transaction_ids": [1], "category": "groceries"}
    if name == "TransactionBulkDeleteRequest":
        return {"transaction_ids": [1]}
    if name == "PayeeRuleUpsertRequest":
        return {"match_pattern": "TRADER JOE", "category": "groceries"}
    if name == "PayeeRuleUpdateRequest":
        return {}
    if name == "PayeeRuleApplyRequest":
        return {}
    if name == "CapExItemCreateRequest":
        return {"name": "Roof", "cost": 15000.0, "start_year": 2030}
    if name == "CapExItemUpdateRequest":
        return {}
    if name == "UserProfileUpdateRequest":
        return {
            "optimization_goal": "heirs",
            "trend_strategy_overrides": {},
            "swr_adjustment": 50.0,
            "change_cap_upper": 5.0,
            "change_cap_lower": 2.5,
            "withdrawal_floor": 90.0,
            "slippage_rate_pct": 0.05,
            "mc_runs": 250,
            "bootstrap_threshold_months": 3,
        }
    if name == "UserProfileResponse":
        return {}
    if name == "PortfolioSleeveInput":
        return {"ticker": "SPY", "target_weight_pct": 100.0}
    if name in ("PortfolioStrategyUpdateRequest", "SavedStrategyCreateRequest"):
        base = {"sleeves": [_build_valid_payload(wc_models.PortfolioSleeveInput)]}
        if name == "SavedStrategyCreateRequest":
            base["name"] = "Core 60/40"
        return base
    if name == "CategoryRuleCreateRequest":
        return {"category_key": "groceries"}
    if name == "CategoryRulePatchRequest":
        return {}
    if name == "CategoryRuleUpdateRequest":
        return {"flow_group": "essential"}
    if name == "CategoryConsolidationMapping":
        return {"source_key": "food", "target_key": "groceries"}
    if name == "CategoryConsolidationRequest":
        return {"mappings": [_build_valid_payload(wc_models.CategoryConsolidationMapping)]}
    if name in ("DatafileCreateRequest", "DatafileRenameRequest"):
        return {"display_name": "Household Plan"}
    if name == "DatafileSwitchRequest":
        return {"slug": "default"}
    if name == "DatafileDuplicateRequest":
        return {"source_slug": "default", "new_display_name": "Copy"}
    if name == "DemoDatafileLoadRequest":
        return {"sample_name": "demo_data"}
    if name == "SimplefinPreviewRequest":
        return {}
    if name == "SimplefinSyncRequest":
        return {"account_mappings": {"sf_1": 1}}
    if name == "CSVPreviewRequest":
        return {"csv_text": "Date,Amount\n2026-01-01,-10.00"}
    if name == "QuickStartPositionItem":
        return {"ticker": "SPY", "shares": 10.0}
    if name == "QuickStartAccountItem":
        return {
            "name": "Brokerage",
            "account_type": "taxable",
            "positions": [_build_valid_payload(wc_models.QuickStartPositionItem)],
        }
    if name == "QuickStartAccountsRequest":
        return {"accounts": [_build_valid_payload(wc_models.QuickStartAccountItem)]}
    if name == "WhatIfOneTimeEvent":
        return {"year": 2030, "amount": -25000.0}
    if name == "WhatIfScenarioRequest":
        return {"one_time_event": _build_valid_payload(wc_models.WhatIfOneTimeEvent)}
    if name == "WhatIfCommitRequest":
        return {"one_time_event": _build_valid_payload(wc_models.WhatIfOneTimeEvent)}
    if name == "WhatIfSaveDatafileRequest":
        return {
            "new_display_name": "Scenario Copy",
            "one_time_event": _build_valid_payload(wc_models.WhatIfOneTimeEvent),
        }
    if name == "BackupImportRequest":
        return {}
    if name == "CapExItemCompleteRequest":
        return {"linked_transaction_id": 1}
    if name == "PollTriggerRequest":
        return {"poll_type": "both"}
    if name == "NetworkAccessUpdateRequest":
        return {"bind_mode": "loopback"}
    if name == "AuthUnlockRequest":
        return {"passcode": "ABCD-EFGH-JKLM"}
    if name == "NetworkPasscodeUpdateRequest":
        return {"passcode": "MyHomePasscode2026!"}
    if name == "ReportRunRequest":
        return {"filters": {"calendar_year": "all"}}
    if name == "ReportConfigPatchRequest":
        return {"sort_order": 100, "expected_version": 1}
    if name == "ReportVisibilityRequest":
        return {"expected_version": 1}
    if name == "SsClaimingSweepRequest":
        return {}
    if name == "UiControlAndStrategyBounds":
        return {}
    raise AssertionError(f"Missing base payload builder for model {name}")


def _set_nested_path(container: Any, path: Tuple[Any, ...], value: Any) -> Any:
    """Sets `value` at `path` inside a deep-copied dict/list structure, creating intermediate containers if needed."""
    if path[:2] == ("params", 0) and isinstance(container, dict) and isinstance(container.get("params"), dict):
        container["params"] = [_build_valid_payload(wc_models.EnsembleParams)]
    cur = container
    for idx, seg in enumerate(path[:-1]):
        nxt = path[idx + 1]
        if isinstance(seg, str):
            if seg not in cur or cur[seg] is None or (isinstance(nxt, int) and not isinstance(cur[seg], list)):
                cur[seg] = [] if isinstance(nxt, int) else {}
            cur = cur[seg]
        elif isinstance(seg, int):
            while len(cur) <= seg:
                cur.append([] if isinstance(nxt, int) else {})
            cur = cur[seg]
    last = path[-1]
    if isinstance(last, str):
        cur[last] = value
    elif isinstance(last, int):
        while len(cur) <= last:
            cur.append(None)
        cur[last] = value
    return container


def test_reflection_fuzz_all_models_reject_nan_inf_and_bool():
    """
    Introspects ALL 63 BaseModel schemas in ebenezer.models and asserts every numeric
    path (scalar, Optional, List, Dict, Union, nested BaseModel) rejects NaN, Inf, -Inf,
    and bool/np.bool_ via both model_validate and model_validate_json.
    """
    all_models = [
        obj
        for _, obj in inspect.getmembers(wc_models, inspect.isclass)
        if obj.__module__ == "ebenezer.models"
        and issubclass(obj, BaseModel)
        and obj is not wc_models._FiniteModel
    ]
    assert len(all_models) == 64

    forbid_extra_names = {
        "AuthUnlockRequest",
        "CapExItemCompleteRequest",
        "DemoDatafileLoadRequest",
        "NetworkAccessUpdateRequest",
        "NetworkPasscodeUpdateRequest",
        "PollTriggerRequest",
        "QuickStartPositionItem",
        "QuickStartAccountItem",
        "QuickStartAccountsRequest",
        "SsClaimingSweepRequest",
        "TransactionCapexLinkSpec",
        "WhatIfOneTimeEvent",
        "WhatIfScenarioRequest",
        "WhatIfCommitRequest",
        "WhatIfSaveDatafileRequest",
    }
    allow_extra_names = {"UserProfileResponse", "BackupImportRequest"}

    total_numeric_paths = 0
    for model_cls in all_models:
        assert model_cls.model_config.get("allow_inf_nan") is False, model_cls.__name__
        if model_cls.__name__ in forbid_extra_names:
            assert model_cls.model_config.get("extra") == "forbid", model_cls.__name__
        elif model_cls.__name__ in allow_extra_names:
            assert model_cls.model_config.get("extra") == "allow", model_cls.__name__

        base_payload = _build_valid_payload(model_cls)
        # Ensure base payload itself is valid before mutating individual paths
        model_cls.model_validate(base_payload)

        numeric_paths = _model_numeric_paths(model_cls)
        for path, _ in numeric_paths:
            total_numeric_paths += 1

            # 1. Python non-finite floats and bool / numpy bool_
            for bad_py in (
                float("nan"),
                float("inf"),
                float("-inf"),
                True,
                False,
                np.bool_(True),
                np.bool_(False),
            ):
                mutated = json.loads(json.dumps(base_payload))
                _set_nested_path(mutated, path, bad_py)
                with pytest.raises(ValidationError):
                    model_cls.model_validate(mutated)

            # 2. JSON string tokens and JSON booleans
            for bad_json_val in ("NaN", "Infinity", "-Infinity", "nan", "inf", "-inf", True, False):
                mutated = json.loads(json.dumps(base_payload))
                _set_nested_path(mutated, path, bad_json_val)
                with pytest.raises(ValidationError):
                    model_cls.model_validate_json(json.dumps(mutated))

            # 3. Unquoted raw JSON NaN / Infinity / -Infinity tokens
            sentinel = "__RAW_NON_FINITE_SENTINEL__"
            mutated = json.loads(json.dumps(base_payload))
            _set_nested_path(mutated, path, sentinel)
            raw_template = json.dumps(mutated)
            for raw_tok in ("NaN", "Infinity", "-Infinity"):
                raw_json = raw_template.replace(f'"{sentinel}"', raw_tok)
                with pytest.raises(ValidationError):
                    model_cls.model_validate_json(raw_json)

    assert total_numeric_paths >= 300


# ---------------------------------------------------------------------------
# 3. UserProfileResponse & BackupImportRequest extra="allow" Hardening
# ---------------------------------------------------------------------------


def test_extra_allow_models_reject_non_finite_floats_but_allow_bools():
    """Verifies extra='allow' schemas reject non-finite floats/Decimals in model_extra while keeping valid bools."""
    ok_prof = UserProfileResponse.model_validate(
        {
            "custom_flag": True,
            "is_retired": False,
            "has_partner": True,
            "custom_note": "ok",
            "inflation_rate": 0.0,
            "big_int": 10**400,
        }
    )
    assert ok_prof.model_extra["custom_flag"] is True
    assert ok_prof.model_extra["is_retired"] is False
    assert ok_prof.inflation_rate == 0.0

    for bad_extra in (
        {"extra_nan": float("nan")},
        {"extra_inf": float("inf")},
        {"extra_ninf": float("-inf")},
        {"extra_np_nan": np.float64("nan")},
        {"extra_dec_nan": Decimal("NaN")},
        {"extra_dec_inf": Decimal("Infinity")},
        {"extra_dec_ninf": Decimal("-Infinity")},
        {"extra_dec_snan": Decimal("sNaN")},
        {"nested": [{"deep_inf": float("-inf")}]},
        {"nested_tuple": (1, Decimal("NaN"))},
        {"nested_set": {float("inf")}},
    ):
        with pytest.raises(ValidationError):
            UserProfileResponse.model_validate(bad_extra)
        with pytest.raises(ValidationError):
            wc_models.BackupImportRequest.model_validate(bad_extra)


def _contains_any_annotation(tp: Any) -> bool:
    if tp is Any:
        return True
    origin = get_origin(tp)
    if origin is not None:
        return any(_contains_any_annotation(arg) for arg in get_args(tp))
    return False


def test_all_any_typed_fields_reject_non_finite_and_allow_bools():
    """
    Confirms every Any-containing field across all 50 BaseModel schemas is discovered
    and rejects non-finite float/Decimal/raw-JSON tokens while permitting legitimate booleans.
    """
    any_fields = set()
    for _, obj in inspect.getmembers(wc_models, inspect.isclass):
        if obj.__module__ == "ebenezer.models" and issubclass(obj, BaseModel) and obj is not wc_models._FiniteModel:
            for fname, finfo in obj.model_fields.items():
                if _contains_any_annotation(finfo.annotation):
                    any_fields.add(f"{obj.__name__}.{fname}")

    assert any_fields == {
        "SimplefinPreviewRequest.mock_payload",
        "SimplefinSyncRequest.mock_payload",
        "BackupImportRequest.account_overrides",
        "UserProfileResponse.trend_strategy_overrides",
        "UserProfileUpdateRequest.trend_strategy_overrides",
        "ReportRunRequest.filters",
        "ReportConfigPatchRequest.saved_filters",
    }

    # Legitimate booleans and finite values must pass on all Dict[str, Any] schemas
    assert wc_models.SimplefinPreviewRequest.model_validate(
        {"mock_payload": {"accounts": [{"id": "a1", "pending": True, "balance": "100.00"}]}}
    ).mock_payload["accounts"][0]["pending"] is True
    assert wc_models.SimplefinSyncRequest.model_validate(
        {"mock_payload": {"accounts": [{"id": "a1", "use_ma": False, "balance": Decimal("100.00")}]}}
    ).mock_payload["accounts"][0]["use_ma"] is False
    assert wc_models.BackupImportRequest.model_validate(
        {"account_overrides": {"1": {"is_retired": True, "selected": False, "big_int": 10**400}}}
    ).account_overrides["1"]["is_retired"] is True
    assert wc_models.UserProfileResponse.model_validate(
        {"trend_strategy_overrides": {"stock-etfs": {"use_ma": False, "active": True}}}
    ).trend_strategy_overrides["stock-etfs"]["use_ma"] is False
    assert wc_models.ReportRunRequest.model_validate(
        {"filters": {"include_closed": True, "min_gain": 100.0}}
    ).filters["include_closed"] is True
    assert wc_models.ReportConfigPatchRequest.model_validate(
        {"saved_filters": {"include_closed": False, "calendar_year": "2025"}}
    ).saved_filters["include_closed"] is False

    bad_values = (
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float64("nan"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("sNaN"),
    )
    for bad in bad_values:
        nested_cases = [
            {"a": bad},
            {"nested": [{"x": bad}]},
            {"nested_tuple": (bad,)},
        ]
        # Decimal("sNaN") is unhashable in Python and cannot be constructed as a set element
        if not (isinstance(bad, Decimal) and bad.is_snan()):
            nested_cases.append({"nested_set": {bad}})
        for nested in nested_cases:
            with pytest.raises(ValidationError):
                wc_models.SimplefinPreviewRequest.model_validate({"mock_payload": nested})
            with pytest.raises(ValidationError):
                wc_models.SimplefinSyncRequest.model_validate({"mock_payload": nested})
            with pytest.raises(ValidationError):
                wc_models.BackupImportRequest.model_validate({"account_overrides": {"1": nested}})
            with pytest.raises(ValidationError):
                wc_models.UserProfileResponse.model_validate({"trend_strategy_overrides": nested})
            with pytest.raises(ValidationError):
                wc_models.ReportRunRequest.model_validate({"filters": nested})
            with pytest.raises(ValidationError):
                wc_models.ReportConfigPatchRequest.model_validate({"saved_filters": nested})

    for raw_tok in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValidationError):
            wc_models.SimplefinPreviewRequest.model_validate_json(
                f'{{"mock_payload": {{"accounts": [{{"balance": {raw_tok}}}]}}}}'
            )
        with pytest.raises(ValidationError):
            wc_models.SimplefinSyncRequest.model_validate_json(
                f'{{"mock_payload": {{"accounts": [{{"transactions": [{{"amount": {raw_tok}}}]}}]}}}}'
            )
        with pytest.raises(ValidationError):
            wc_models.BackupImportRequest.model_validate_json(
                f'{{"account_overrides": {{"1": {{"bal": {raw_tok}}}}}}}'
            )
        with pytest.raises(ValidationError):
            wc_models.UserProfileResponse.model_validate_json(
                f'{{"trend_strategy_overrides": {{"stocks": {{"ma": {raw_tok}}}}}}}'
            )
        with pytest.raises(ValidationError):
            wc_models.ReportRunRequest.model_validate_json(
                f'{{"filters": {{"min_gain": {raw_tok}}}}}'
            )
        with pytest.raises(ValidationError):
            wc_models.ReportConfigPatchRequest.model_validate_json(
                f'{{"saved_filters": {{"min_gain": {raw_tok}}}}}'
            )


# ---------------------------------------------------------------------------
# 4. FastAPI Route HTTP 422 Integration Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_token", ['"NaN"', '"Infinity"', '"-Infinity"', "NaN", "Infinity", "-Infinity", "true", "false"])
def test_fastapi_routes_reject_nan_inf_bool_with_422(api_client: TestClient, raw_token: str):
    """Sends non-finite and boolean tokens across scalar, Optional, List, Dict, and nested FastAPI endpoints."""
    route_cases = [
        ("PATCH", "/api/profile", f'{{"inflation_rate": {raw_token}}}'),
        ("PATCH", "/api/profile", f'{{"ss_annual_fra": {raw_token}}}'),
        ("PATCH", "/api/profile", f'{{"expected_version": {raw_token}}}'),
        ("PATCH", "/api/profile", f'{{"birth_year": {raw_token}}}'),
        ("PATCH", "/api/profile", f'{{"swr_adjustment": {raw_token}}}'),
        ("PATCH", "/api/profile", f'{{"bootstrap_threshold_months": {raw_token}}}'),
        ("POST", "/api/accounts", f'{{"name": "Chk", "account_type": "checking", "apy_yield": {raw_token}}}'),
        ("POST", "/api/accounts", f'{{"name": "IRA", "account_type": "traditional", "is_inherited": true, "inherited_rule": "10yr", "inherited_final_year": {raw_token}}}'),
        ("POST", "/api/transactions", f'{{"account_id": {raw_token}, "posted_date": "2026-01-15", "amount": -10.0}}'),
        ("POST", "/api/transactions", f'{{"account_id": 1, "posted_date": "2026-01-15", "amount": -10.0, "splits": [{{"amount": {raw_token}}}]}}'),
        ("POST", "/api/capex", f'{{"name": "Car", "cost": {raw_token}, "start_year": 2030}}'),
        ("POST", "/api/capex", f'{{"name": "Car", "cost": 20000.0, "start_year": {raw_token}}}'),
        ("POST", "/api/projections/what-if", f'{{"annual_spending": {raw_token}}}'),
        ("POST", "/api/projections/what-if", f'{{"one_time_event": {{"year": 2030, "amount": {raw_token}}}}}'),
        ("POST", "/api/projections/what-if", f'{{"one_time_event": {{"year": {raw_token}, "amount": -1000.0}}}}'),
        (
            "POST",
            "/api/onboarding/quick-start-accounts",
            f'{{"accounts": [{{"name": "Brok", "account_type": "taxable", "cash_balance": {raw_token}}}]}}',
        ),
        (
            "POST",
            "/api/onboarding/quick-start-accounts",
            f'{{"accounts": [{{"name": "Brok", "account_type": "taxable", "positions": [{{"ticker": "SPY", "shares": {raw_token}}}]}}]}}',
        ),
        (
            "PUT",
            "/api/portfolio/strategy",
            f'{{"sleeves": [{{"ticker": "SPY", "target_weight_pct": {raw_token}}}]}}',
        ),
        (
            "POST",
            "/api/transactions/import-simplefin",
            f'{{"account_id": {raw_token}}}',
        ),
        (
            "POST",
            "/api/transactions/import-simplefin",
            f'{{"account_mappings": {{"sf_1": {raw_token}}}}}',
        ),
    ]
    for method, url, raw_body in route_cases:
        resp = api_client.request(
            method,
            url,
            content=raw_body.encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422, f"{method} {url} with {raw_body} returned {resp.status_code}: {resp.text}"


@pytest.mark.parametrize("raw_tok", ["NaN", "Infinity", "-Infinity"])
def test_simplefin_routes_reject_non_finite_mock_payload_with_422(api_client: TestClient, raw_tok: str):
    """
    Reproduces Challenger Probe 5: when enable_simplefin is True, FastAPI SimpleFIN
    preview and import routes must reject NaN/Infinity/-Infinity inside mock_payload
    with HTTP 422 while still accepting legitimate boolean flags like pending=True.
    """
    enable_resp = api_client.patch("/api/profile", json={"enable_simplefin": True})
    assert enable_resp.status_code == 200, enable_resp.text

    preview_bad_bal = (
        f'{{"mock_payload": {{"accounts": [{{"id": "a1", "name": "Chk", "balance": {raw_tok}, "transactions": []}}]}}}}'
    )
    preview_bad_tx = (
        f'{{"mock_payload": {{"accounts": [{{"id": "a1", "name": "Chk", "balance": "100.00", '
        f'"transactions": [{{"id": "t1", "posted": 1700000000, "amount": {raw_tok}, "description": "Test"}}]}}]}}}}'
    )
    for endpoint in ("/api/transactions/preview-simplefin", "/api/transactions/import-simplefin"):
        for raw_body in (preview_bad_bal, preview_bad_tx):
            resp = api_client.post(
                endpoint,
                content=raw_body.encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert resp.status_code == 422, f"POST {endpoint} with {raw_body} returned {resp.status_code}: {resp.text}"

    valid_preview = api_client.post(
        "/api/transactions/preview-simplefin",
        json={
            "mock_payload": {
                "accounts": [
                    {
                        "id": "a1",
                        "name": "Chk",
                        "balance": "100.00",
                        "transactions": [
                            {
                                "id": "t1",
                                "posted": 1700000000,
                                "amount": "-12.34",
                                "pending": True,
                                "description": "Coffee",
                            }
                        ],
                    }
                ]
            }
        },
    )
    assert valid_preview.status_code == 200, valid_preview.text


# ---------------------------------------------------------------------------
# 5. inflation_rate [0.0, 0.20] & BacktestMetrics.profit_factor Sanitization
# ---------------------------------------------------------------------------


def test_inflation_rate_strict_zero_floor_and_upper_bound(api_client: TestClient):
    """Verifies PATCH /api/profile accepts 0.0 and 0.20 while rejecting < 0.0 and > 0.20."""
    for ok_val in (0.0, 0.20):
        r_ok = api_client.patch("/api/profile", json={"inflation_rate": ok_val})
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json()["inflation_rate"] == pytest.approx(ok_val, abs=1e-6)

    for bad_val in (-0.0001, -0.05, 0.2001):
        r_bad = api_client.patch("/api/profile", json={"inflation_rate": bad_val})
        assert r_bad.status_code == 422


def test_backtest_metrics_sanitizes_inf_profit_factor_to_none():
    """
    Verifies calculate_profit_factor keeps returning float('inf') on zero-loss winning trades
    while calculate_backtest_metrics sanitizes non-finite profit_factor to None for BacktestMetrics.
    """
    assert calculate_profit_factor([{"net_gain": 1.15}]) == float("inf")

    dates = pd.date_range("2025-01-02", periods=5, freq="B").to_numpy()
    equity = np.array([1.0, 1.02, 1.05, 1.08, 1.12], dtype=float)
    signals = np.ones(len(equity), dtype=float)
    winning_trade = TradeLogEntry(
        ticker="SPY",
        open_date=date(2025, 1, 2),
        open_price=100.0,
        close_date=date(2025, 1, 8),
        close_price=112.0,
        trade_type=TradeType.COMPLETED,
        raw_gain=1.12,
        net_gain=1.12,
        duration_days=6,
    )
    metrics = calculate_backtest_metrics(
        equity_curve=equity,
        dates=dates,
        trades=[winning_trade],
        signals=signals,
        fvi=0,
        initial_capital=1.0,
    )
    assert metrics.profit_factor is None
    serialized = metrics.model_dump_json()
    assert "Infinity" not in serialized
    assert json.loads(serialized)["profit_factor"] is None
