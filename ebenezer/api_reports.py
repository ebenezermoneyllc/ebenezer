"""
Built-In Reports FastAPI Routes for Ebenezer Money.

Registered onto `FastAPI` via `register_reports_routes(app, runtime_ns=...)` with strictly
one-way imports (`ebenezer.main -> ebenezer.api_reports`) and zero deferred inside-function
imports.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from ebenezer.datafile_manager import resolve_active_db_path
from ebenezer.db.accounts_and_portfolios import list_accounts
from ebenezer.db.connection import (
    ConflictError,
    get_system_state,
    init_database,
)
from ebenezer.db.reports_repository import (
    get_report_config,
    list_report_configs,
    upsert_report_config,
    validate_report_id,
)
from ebenezer.models import (
    ReportConfigPatchRequest,
    ReportRunRequest,
    ReportVisibilityRequest,
)
from ebenezer.reports import (
    RegisteredReport,
    discover_reports,
    export_report_csv,
    get_report_by_id,
    run_report_by_id,
    validate_and_normalize_report_filters,
)
from ebenezer.reports.builtin.capital_gains import get_capital_gains_available_years
from ebenezer.reports.builtin.cashflow_query import get_cashflow_available_years
from ebenezer.snapshot_sync import clear_dashboard_payload_cache

logger = logging.getLogger("ebenezer.reports")

CASHFLOW_PERIOD_REPORT_IDS: Tuple[str, ...] = (
    "spending_by_category",
    "cash_flow_by_period",
    "payee_summary",
)
TAX_YEAR_REPORT_IDS: Tuple[str, ...] = ("tax_deductions_and_contributions",)

__all__ = [
    "register_reports_routes",
]


def _resolve_dep(runtime_ns: Any, attr_name: str, default_val: Any) -> Any:
    if runtime_ns is not None and hasattr(runtime_ns, attr_name):
        return getattr(runtime_ns, attr_name)
    return default_val


def _resolve_db_path_from_ns(runtime_ns: Any) -> Path:
    if runtime_ns is not None and hasattr(runtime_ns, "_resolve_db_path"):
        return Path(getattr(runtime_ns, "_resolve_db_path")())
    resolver = _resolve_dep(runtime_ns, "resolve_active_db_path", resolve_active_db_path)
    return Path(resolver())


def _hydrate_report_metadata(
    entry: RegisteredReport,
    cfg: Optional[Dict[str, Any]],
    *,
    cap_gains_years: Optional[Tuple[List[str], int]] = None,
    cashflow_years: Optional[Tuple[List[str], int]] = None,
) -> Tuple[Dict[str, Any], int]:
    meta = entry.to_metadata_dict()
    rid = entry.definition.report_id
    if rid == "capital_gains" and cap_gains_years is not None:
        avail_years, today_year = cap_gains_years
        years_union = sorted({*avail_years, str(today_year)}, reverse=True)
        for filt in meta.get("filters", []):
            if filt.get("key") == "calendar_year":
                filt["options"] = [
                    {"value": "all", "label": "All Years"},
                    *[{"value": yr, "label": yr} for yr in years_union],
                    {"value": "custom", "label": "Custom dates"},
                ]
                filt["default"] = (
                    str(today_year) if str(today_year) in avail_years else "all"
                )
                break
    elif rid in CASHFLOW_PERIOD_REPORT_IDS and cashflow_years is not None:
        avail_years, today_year = cashflow_years
        years_union = sorted({*avail_years, str(today_year)}, reverse=True)
        for filt in meta.get("filters", []):
            if filt.get("key") == "calendar_year":
                filt["options"] = [
                    {"value": "last_12m", "label": "Last 12 Months"},
                    {"value": "ytd", "label": "Year to Date"},
                    {"value": "all", "label": "All Years"},
                    *[{"value": yr, "label": yr} for yr in years_union],
                    {"value": "custom", "label": "Custom dates"},
                ]
                filt["default"] = "last_12m"
                break
    elif rid in TAX_YEAR_REPORT_IDS and cashflow_years is not None:
        avail_years, today_year = cashflow_years
        years_union = sorted({*avail_years, str(today_year)}, reverse=True)
        for filt in meta.get("filters", []):
            if filt.get("key") == "calendar_year":
                filt["options"] = [
                    *[{"value": yr, "label": yr} for yr in years_union],
                    {"value": "ytd", "label": "Year to Date"},
                    {"value": "last_12m", "label": "Last 12 Months"},
                    {"value": "all", "label": "All Years"},
                    {"value": "custom", "label": "Custom dates"},
                ]
                filt["default"] = str(today_year)
                break

    is_hidden = bool(cfg["is_hidden"]) if cfg is not None else False
    default_display_mode = (
        str(cfg["default_display_mode"])
        if cfg is not None
        else entry.definition.default_display_mode
    )
    cfg_chart = str(cfg["default_chart_type"]) if cfg is not None else ""
    default_chart_type = (
        cfg_chart
        if cfg_chart in entry.definition.allowed_chart_types
        else entry.definition.default_chart_type
    )
    saved_filters = dict(cfg["saved_filters"]) if cfg is not None else {}
    saved_filters.pop("available_years", None)
    sort_order = int(cfg["sort_order"]) if cfg is not None else 0
    config_version = int(cfg["version"]) if cfg is not None else None

    meta["is_hidden"] = is_hidden
    meta["default_display_mode"] = default_display_mode
    meta["default_chart_type"] = default_chart_type
    meta["saved_filters"] = saved_filters
    meta["sort_order"] = sort_order
    meta["config_version"] = config_version
    return meta, sort_order


def _parse_query_filters_for_report(
    entry: RegisteredReport,
    request: Request,
    cfg: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    spec_by_key = {f.key: f for f in entry.definition.filters}
    saved_base: Dict[str, Any] = {}
    if cfg is not None and isinstance(cfg.get("saved_filters"), dict):
        for k, v in cfg["saved_filters"].items():
            if k in spec_by_key:
                saved_base[k] = v

    qp = request.query_params
    incoming: Dict[str, Any] = {}
    for key in qp.keys():
        if key == "year" and "year" not in spec_by_key and "calendar_year" in spec_by_key:
            target_key = "calendar_year"
            if "calendar_year" in qp:
                continue
        else:
            target_key = key

        spec = spec_by_key.get(target_key)
        if spec is not None and spec.filter_type == "account_multi":
            raw_items = qp.getlist(key)
            parsed_ids: List[int] = []
            for item in raw_items:
                for token in str(item).split(","):
                    clean_tok = token.strip()
                    if not clean_tok:
                        continue
                    try:
                        parsed_ids.append(int(clean_tok))
                    except ValueError as exc:
                        raise ValueError(
                            f"Filter '{target_key}' account IDs must be integers; got {clean_tok!r}."
                        ) from exc
            incoming[target_key] = parsed_ids
        else:
            incoming[target_key] = qp.get(key)

    if (
        ("start_date" in incoming or "end_date" in incoming)
        and "calendar_year" not in incoming
        and "calendar_year" in spec_by_key
    ):
        incoming["calendar_year"] = "custom"

    merged = {**saved_base, **incoming}
    merged.pop("available_years", None)
    return merged


def _strip_internal_applied_filter_keys(
    report_id: str, result: Dict[str, Any]
) -> Dict[str, Any]:
    _ = report_id
    applied = result.get("applied_filters")
    if isinstance(applied, dict) and "available_years" in applied:
        avail = applied.pop("available_years")
        result.setdefault("available_years", avail)
    return result


def register_reports_routes(
    app: FastAPI,
    runtime_ns: Any = None,
) -> Dict[str, Any]:
    """Mounts `/api/reports*` routes onto `app` and returns registered route callables."""

    @app.get("/api/reports")
    async def api_list_reports():
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        list_accts_fn = _resolve_dep(runtime_ns, "list_accounts", list_accounts)

        def _load_catalog() -> Dict[str, Any]:
            init_fn(db_path=db_path)
            snapshot = discover_reports()
            configs_by_id = list_report_configs(db_path=db_path)
            accounts = list_accts_fn(db_path=db_path)
            cap_gains_years: Optional[Tuple[List[str], int]] = None
            if "capital_gains" in snapshot.reports:
                cap_gains_years = get_capital_gains_available_years(db_path=db_path)
            cashflow_years: Optional[Tuple[List[str], int]] = None
            if any(
                r_key in snapshot.reports
                for r_key in (*CASHFLOW_PERIOD_REPORT_IDS, *TAX_YEAR_REPORT_IDS)
            ):
                cashflow_years = get_cashflow_available_years(db_path=db_path)

            hydrated_entries: List[Tuple[int, int, Dict[str, Any]]] = []
            for idx, rid in enumerate(snapshot.ordered_ids):
                entry = snapshot.reports[rid]
                meta, sort_order = _hydrate_report_metadata(
                    entry,
                    configs_by_id.get(rid),
                    cap_gains_years=cap_gains_years,
                    cashflow_years=cashflow_years,
                )
                hydrated_entries.append((sort_order, idx, meta))

            hydrated_entries.sort(key=lambda item: (item[0], item[1]))
            visible_reports: List[Dict[str, Any]] = []
            hidden_reports: List[Dict[str, Any]] = []
            for _, _, meta in hydrated_entries:
                if meta["is_hidden"]:
                    hidden_reports.append(meta)
                else:
                    visible_reports.append(meta)

            return {
                "reports": visible_reports,
                "hidden_reports": hidden_reports,
                "accounts": accounts,
            }

        payload = await asyncio.to_thread(_load_catalog)
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    @app.post("/api/reports/{report_id}/run")
    async def api_run_report_post(
        report_id: str,
        req: Optional[ReportRunRequest] = Body(default=None),
    ):
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        try:
            clean_id = validate_report_id(report_id)
        except ValueError as exc:
            logger.info("Invalid report_id on run (%s): %s", report_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        raw_filters = dict(req.filters) if req is not None else {}
        raw_filters.pop("available_years", None)

        def _exec() -> Dict[str, Any]:
            init_fn(db_path=db_path)
            res = run_report_by_id(clean_id, raw_filters, db_path=db_path)
            return _strip_internal_applied_filter_keys(clean_id, res)

        try:
            result = await asyncio.to_thread(_exec)
        except LookupError as exc:
            logger.info("Report lookup missed (%s): %s", clean_id, exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            logger.info("Validation error running report '%s': %s", clean_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})

    @app.get("/api/reports/{report_id}/run")
    async def api_run_report_get(report_id: str, request: Request):
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        try:
            clean_id = validate_report_id(report_id)
        except ValueError as exc:
            logger.info("Invalid report_id on GET run (%s): %s", report_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _exec() -> Dict[str, Any]:
            init_fn(db_path=db_path)
            entry = get_report_by_id(clean_id)
            cfg = get_report_config(clean_id, db_path=db_path)
            raw_filters = _parse_query_filters_for_report(entry, request, cfg)
            res = run_report_by_id(clean_id, raw_filters, db_path=db_path)
            return _strip_internal_applied_filter_keys(clean_id, res)

        try:
            result = await asyncio.to_thread(_exec)
        except LookupError as exc:
            logger.info("Report lookup missed (%s): %s", clean_id, exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            logger.info("Validation error running GET report '%s': %s", clean_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=result, headers={"Cache-Control": "no-store"})

    @app.post("/api/reports/{report_id}/export.csv")
    async def api_export_report_csv_post(
        report_id: str,
        req: Optional[ReportRunRequest] = Body(default=None),
    ):
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        try:
            clean_id = validate_report_id(report_id)
        except ValueError as exc:
            logger.info("Invalid report_id on CSV export (%s): %s", report_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        raw_filters = dict(req.filters) if req is not None else {}
        raw_filters.pop("available_years", None)

        def _exec_csv() -> str:
            init_fn(db_path=db_path)
            entry = get_report_by_id(clean_id)
            res = run_report_by_id(clean_id, raw_filters, db_path=db_path)
            return export_report_csv(entry.definition, res)

        try:
            csv_text = await asyncio.to_thread(_exec_csv)
        except LookupError as exc:
            logger.info("Report lookup missed on CSV export (%s): %s", clean_id, exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            logger.info("Validation error exporting CSV for report '%s': %s", clean_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=csv_text.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{clean_id}.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/reports/{report_id}/export.csv")
    async def api_export_report_csv_get(report_id: str, request: Request):
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        try:
            clean_id = validate_report_id(report_id)
        except ValueError as exc:
            logger.info("Invalid report_id on GET CSV export (%s): %s", report_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _exec_csv() -> str:
            init_fn(db_path=db_path)
            entry = get_report_by_id(clean_id)
            cfg = get_report_config(clean_id, db_path=db_path)
            raw_filters = _parse_query_filters_for_report(entry, request, cfg)
            res = run_report_by_id(clean_id, raw_filters, db_path=db_path)
            return export_report_csv(entry.definition, res)

        try:
            csv_text = await asyncio.to_thread(_exec_csv)
        except LookupError as exc:
            logger.info("Report lookup missed on GET CSV export (%s): %s", clean_id, exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError) as exc:
            logger.info("Validation error exporting GET CSV for report '%s': %s", clean_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=csv_text.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{clean_id}.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.patch("/api/reports/{report_id}/config")
    async def api_patch_report_config(report_id: str, req: ReportConfigPatchRequest):
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        sys_state_fn = _resolve_dep(runtime_ns, "get_system_state", get_system_state)
        clear_cache_fn = _resolve_dep(
            runtime_ns, "clear_dashboard_payload_cache", clear_dashboard_payload_cache
        )
        try:
            clean_id = validate_report_id(report_id)
        except ValueError as exc:
            logger.info("Invalid report_id on config patch (%s): %s", report_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _exec_patch() -> Dict[str, Any]:
            init_fn(db_path=db_path)
            snapshot = discover_reports()
            entry = snapshot.reports.get(clean_id)
            existing_cfg = get_report_config(clean_id, db_path=db_path)
            if entry is None and existing_cfg is None:
                raise LookupError(f"Unknown report_id '{clean_id}'.")

            if (
                req.default_chart_type is not None
                and entry is not None
                and req.default_chart_type not in entry.definition.allowed_chart_types
            ):
                raise ValueError(
                    f"default_chart_type {req.default_chart_type!r} is not allowed for report "
                    f"'{clean_id}' ({entry.definition.allowed_chart_types})."
                )

            clean_saved_filters: Optional[Dict[str, Any]] = None
            if req.saved_filters is not None:
                raw_saved = dict(req.saved_filters)
                raw_saved.pop("available_years", None)
                if entry is not None:
                    normalized = validate_and_normalize_report_filters(
                        entry.definition, raw_saved
                    )
                    clean_saved_filters = {k: normalized[k] for k in raw_saved.keys()}
                else:
                    clean_saved_filters = raw_saved

            eff_mode = req.default_display_mode
            eff_chart = req.default_chart_type
            if existing_cfg is None and entry is not None:
                if eff_mode is None:
                    eff_mode = entry.definition.default_display_mode
                if eff_chart is None:
                    eff_chart = entry.definition.default_chart_type

            updated = upsert_report_config(
                clean_id,
                is_hidden=req.is_hidden,
                default_display_mode=eff_mode,
                default_chart_type=eff_chart,
                saved_filters=clean_saved_filters,
                sort_order=req.sort_order,
                expected_version=req.expected_version,
                db_path=db_path,
            )
            clear_cache_fn()
            state_rev = int(sys_state_fn(db_path=db_path)["state_revision"])
            return {**updated, "state_revision": state_rev}

        try:
            payload = await asyncio.to_thread(_exec_patch)
        except LookupError as exc:
            logger.info("Report lookup missed on config patch (%s): %s", clean_id, exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            logger.warning("Optimistic concurrency conflict on report '%s' config: %s", clean_id, exc)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            logger.info("Validation error on report '%s' config patch: %s", clean_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    async def _set_report_visibility(
        report_id: str,
        *,
        is_hidden: bool,
        req: Optional[ReportVisibilityRequest],
    ) -> JSONResponse:
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        sys_state_fn = _resolve_dep(runtime_ns, "get_system_state", get_system_state)
        clear_cache_fn = _resolve_dep(
            runtime_ns, "clear_dashboard_payload_cache", clear_dashboard_payload_cache
        )
        try:
            clean_id = validate_report_id(report_id)
        except ValueError as exc:
            logger.info("Invalid report_id on visibility toggle (%s): %s", report_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        exp_ver = req.expected_version if req is not None else None

        def _exec_vis() -> Dict[str, Any]:
            init_fn(db_path=db_path)
            snapshot = discover_reports()
            entry = snapshot.reports.get(clean_id)
            existing_cfg = get_report_config(clean_id, db_path=db_path)
            if entry is None and existing_cfg is None:
                raise LookupError(f"Unknown report_id '{clean_id}'.")

            eff_mode = (
                entry.definition.default_display_mode
                if (existing_cfg is None and entry is not None)
                else None
            )
            eff_chart = (
                entry.definition.default_chart_type
                if (existing_cfg is None and entry is not None)
                else None
            )
            updated = upsert_report_config(
                clean_id,
                is_hidden=is_hidden,
                default_display_mode=eff_mode,
                default_chart_type=eff_chart,
                expected_version=exp_ver,
                db_path=db_path,
            )
            clear_cache_fn()
            state_rev = int(sys_state_fn(db_path=db_path)["state_revision"])
            return {**updated, "state_revision": state_rev}

        try:
            payload = await asyncio.to_thread(_exec_vis)
        except LookupError as exc:
            logger.info("Report lookup missed on visibility toggle (%s): %s", clean_id, exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            logger.warning(
                "Optimistic concurrency conflict on report '%s' visibility: %s", clean_id, exc
            )
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            logger.info("Validation error on report '%s' visibility toggle: %s", clean_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    @app.post("/api/reports/{report_id}/hide")
    async def api_hide_report(
        report_id: str,
        req: Optional[ReportVisibilityRequest] = Body(default=None),
    ):
        return await _set_report_visibility(report_id, is_hidden=True, req=req)

    @app.post("/api/reports/{report_id}/unhide")
    async def api_unhide_report(
        report_id: str,
        req: Optional[ReportVisibilityRequest] = Body(default=None),
    ):
        return await _set_report_visibility(report_id, is_hidden=False, req=req)

    return {
        "api_list_reports": api_list_reports,
        "api_run_report_post": api_run_report_post,
        "api_run_report_get": api_run_report_get,
        "api_export_report_csv_post": api_export_report_csv_post,
        "api_export_report_csv_get": api_export_report_csv_get,
        "api_patch_report_config": api_patch_report_config,
        "api_hide_report": api_hide_report,
        "api_unhide_report": api_unhide_report,
    }
