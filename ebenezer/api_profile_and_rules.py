"""
Profile, Datafiles, Saved Strategies, Category/Payee Rules & What-If Scenario Routes for Ebenezer Money.

Registered onto `FastAPI` via `register_profile_and_rules_routes(app, runtime_ns=...)`
with strictly one-way imports (`ebenezer.main -> ebenezer.api_profile_and_rules`).
"""

from contextlib import nullcontext
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from ebenezer.api_exports_and_imports import SAMPLES_DIR
from ebenezer.config import InvalidInputError, STATUTORY_TAX_MODEL_YEAR
from ebenezer.datafile_manager import (
    create_datafile,
    delete_datafile,
    duplicate_datafile,
    ensure_demo_datafile,
    get_datafiles_status_readonly,
    is_demo_datafile_slug,
    list_datafiles,
    load_bundled_sample_dict,
    rename_datafile,
    resolve_active_db_path,
    switch_datafile,
)
from ebenezer.db.accounts_and_portfolios import (
    create_saved_strategy,
    delete_saved_strategy,
    list_saved_strategies,
)
from ebenezer.db.capex_repository import create_capex_item
from ebenezer.db.cashflow_telemetry import compute_register_cash_flow_telemetry
from ebenezer.db.categories_and_payees import (
    apply_category_consolidation,
    apply_payee_rules_to_existing_transactions,
    create_category_rule,
    delete_category_rule,
    delete_payee_rule,
    list_category_rules,
    list_payee_autocomplete_suggestions,
    list_payee_rules,
    preview_category_consolidation,
    update_category_rule,
    update_payee_rule,
    upsert_category_rule,
    upsert_payee_rule,
)
from ebenezer.db.connection import (
    ConflictError,
    DB_WRITE_LOCK,
    bump_state_revision,
    get_db_connection,
    init_database,
)
from ebenezer.db.profile_and_quotes import get_user_profile, update_user_profile
from ebenezer.db.transactions_bulk_and_onboarding import create_quick_start_accounts_batch
from ebenezer.finance.dp_common import DP_PRECISION_HIGH
from ebenezer.finance.portfolio_engine import collect_sleeves_required_eod_tickers
from ebenezer.finance.tax_engine import get_tax_assumptions_reference
from ebenezer.market_data import (
    ensure_market_data_seeded,
    seed_offline_market_data_if_available,
)
from ebenezer.models import (
    CategoryConsolidationRequest,
    CategoryRuleCreateRequest,
    CategoryRulePatchRequest,
    CategoryRuleUpdateRequest,
    DatafileCreateRequest,
    DatafileDuplicateRequest,
    DatafileRenameRequest,
    DatafileSwitchRequest,
    DemoDatafileLoadRequest,
    PayeeRuleApplyRequest,
    PayeeRuleUpdateRequest,
    PayeeRuleUpsertRequest,
    QuickStartAccountsRequest,
    SavedStrategyCreateRequest,
    UserProfileResponse,
    UserProfileUpdateRequest,
    WhatIfCommitRequest,
    WhatIfSaveDatafileRequest,
    WhatIfScenarioRequest,
)
from ebenezer.progress_tracker import OperationCancelledError, progress_scope
from ebenezer.snapshot_sync import (
    apply_what_if_paycheck_adjustment_in_conn,
    clear_dashboard_payload_cache,
    evaluate_what_if_scenario,
    resolve_what_if_mutations,
)

logger = logging.getLogger("ebenezer")

__all__ = ["register_profile_and_rules_routes"]


def _resolve_dep(runtime_ns: Any, attr_name: str, default_val: Any) -> Any:
    if runtime_ns is not None and hasattr(runtime_ns, attr_name):
        return getattr(runtime_ns, attr_name)
    return default_val


def _resolve_ActiveDbPath(runtime_ns: Any) -> Path:
    fn = _resolve_dep(runtime_ns, "_resolve_db_path", resolve_active_db_path)
    return Path(fn())


def register_profile_and_rules_routes(
    app: FastAPI,
    runtime_ns: Any = None,
) -> Dict[str, Any]:
    """Registers datafile, profile, saved-strategy, category/payee-rule, and What-If routes onto `app`."""
    @app.get("/api/datafiles")
    def api_list_datafiles():
        return list_datafiles()


    @app.post("/api/datafiles")
    def api_create_datafile(req: DatafileCreateRequest):
        try:
            df_status = get_datafiles_status_readonly()
            prev_slug = str(df_status.get("active_slug") or "")
            prev_db = _resolve_ActiveDbPath(runtime_ns)
            seed_prof = prev_db if (prev_db.is_file() and not is_demo_datafile_slug(prev_slug)) else None
            return create_datafile(
                display_name=req.display_name,
                switch_to=req.switch_to,
                seed_market_from_db=prev_db if prev_db.is_file() else None,
                seed_profile_from_db=seed_prof,
            )
        except ValueError as exc:
            logger.info("Datafile create error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.post("/api/datafiles/switch")
    def api_switch_datafile(req: DatafileSwitchRequest):
        try:
            return switch_datafile(slug=req.slug)
        except ValueError as exc:
            logger.info("Datafile switch error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.post("/api/datafiles/duplicate")
    def api_duplicate_datafile(req: DatafileDuplicateRequest):
        try:
            return duplicate_datafile(
                source_slug=req.source_slug,
                new_display_name=req.new_display_name,
                switch_to=req.switch_to,
            )
        except ValueError as exc:
            logger.info("Datafile duplicate error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.patch("/api/datafiles/{slug}")
    def api_rename_datafile(slug: str, req: DatafileRenameRequest):
        try:
            return rename_datafile(slug=slug, new_display_name=req.display_name)
        except ValueError as exc:
            logger.info("Datafile rename error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.delete("/api/datafiles/{slug}")
    def api_delete_datafile(slug: str):
        try:
            res = delete_datafile(slug=slug)
            clear_dashboard_payload_cache()
            return res
        except ValueError as exc:
            logger.info("Datafile delete error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.post("/api/datafiles/load-demo")
    def api_load_demo_datafile(req: Optional[DemoDatafileLoadRequest] = Body(default=None)):
        raw_sample = req.sample_name if req is not None else "demo_data"
        samples_dir: Path = _resolve_dep(runtime_ns, "SAMPLES_DIR", SAMPLES_DIR)
        try:
            clean_sample, _, demo_dict = load_bundled_sample_dict(
                raw_sample,
                samples_dir=samples_dir,
            )
            res = ensure_demo_datafile(demo_dict, sample_name=clean_sample)
            _resolve_dep(
                runtime_ns,
                "seed_offline_market_data_if_available",
                seed_offline_market_data_if_available,
            )(db_path=Path(res["datafile"]["db_path"]))
            return res
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            logger.info("Load demo datafile error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/profile", response_model=UserProfileResponse)
    def api_get_profile():
        return get_user_profile(db_path=_resolve_ActiveDbPath(runtime_ns))


    @app.get("/api/tax-assumptions")
    def api_get_tax_assumptions(year: int = STATUTORY_TAX_MODEL_YEAR):
        """Exposes canonical statutory tax, deduction, senior bonus, and healthcare assumptions."""
        return get_tax_assumptions_reference(tax_year=year)


    @app.patch("/api/profile", response_model=UserProfileResponse)
    @app.put("/api/profile", response_model=UserProfileResponse)
    def api_update_profile(req: UserProfileUpdateRequest):
        try:
            updates = req.model_dump(exclude_unset=True)
            exp_ver = updates.pop("expected_version", None)
            return update_user_profile(updates, expected_version=exp_ver, db_path=_resolve_ActiveDbPath(runtime_ns))
        except ConflictError as exc:
            logger.info("Optimistic concurrency conflict on profile update: %s", exc)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            logger.info("Validation error on profile update: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/saved-strategies")
    def api_list_saved_strategies():
        return {"strategies": list_saved_strategies(db_path=_resolve_ActiveDbPath(runtime_ns))}


    @app.post("/api/saved-strategies")
    def api_create_saved_strategy(req: SavedStrategyCreateRequest):
        db_path = _resolve_ActiveDbPath(runtime_ns)
        try:
            sleeve_dicts = [s.model_dump() for s in req.sleeves]
            non_cash = collect_sleeves_required_eod_tickers(sleeve_dicts, db_path=db_path)
            if non_cash:
                ensure_market_data_seeded(db_path=db_path, extra_tickers=non_cash)
            return create_saved_strategy(name=req.name, sleeves=sleeve_dicts, db_path=db_path)
        except ValueError as exc:
            logger.info("Saved strategy validation error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.delete("/api/saved-strategies/{strategy_id}")
    def api_delete_saved_strategy(strategy_id: str):
        deleted = delete_saved_strategy(strategy_id, db_path=_resolve_ActiveDbPath(runtime_ns))
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Saved strategy '{strategy_id}' not found.")
        return {"deleted": True, "id": strategy_id}

    @app.get("/api/categories")
    def api_list_categories():
        db_path = _resolve_ActiveDbPath(runtime_ns)
        cf = compute_register_cash_flow_telemetry(db_path=db_path)
        return {
            "rules": list_category_rules(db_path=db_path),
            "categories": cf["category_summary"],
        }


    @app.post("/api/categories")
    def api_create_category_rule(req: CategoryRuleCreateRequest):
        try:
            return create_category_rule(
                category_key=req.category_key,
                flow_group=req.flow_group,
                tax_group=req.tax_group,
                annual_max_dollars=req.annual_max_dollars,
                display_name=req.display_name,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/categories/consolidate-preview")
    def api_preview_category_consolidation():
        db_path = _resolve_ActiveDbPath(runtime_ns)
        init_database(db_path=db_path)
        return preview_category_consolidation(db_path=db_path)


    @app.post("/api/categories/consolidate")
    def api_apply_category_consolidation(req: CategoryConsolidationRequest):
        try:
            with DB_WRITE_LOCK:
                backup_info: Optional[Dict[str, Any]] = None
                if req.duplicate_backup_first:
                    df_cur = list_datafiles()
                    cur_slug = df_cur["active_slug"]
                    cur_name = df_cur["active_display_name"] or "My Household"
                    backup_info = duplicate_datafile(
                        source_slug=cur_slug,
                        new_display_name=f"{cur_name} (Pre-Consolidation Backup)",
                        switch_to=False,
                    )
                db_path = _resolve_ActiveDbPath(runtime_ns)
                apply_cat_fn = _resolve_dep(runtime_ns, "apply_category_consolidation", apply_category_consolidation)
                res = apply_cat_fn(
                    mappings=[m.model_dump() for m in req.mappings],
                    db_path=db_path,
                )
                if backup_info is not None:
                    res["backup_datafile"] = backup_info.get("datafile")
                    res["datafiles"] = get_datafiles_status_readonly()
                return res
        except ValueError as exc:
            logger.info("Category consolidation validation error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.put("/api/categories/{category_key:path}")
    def api_upsert_category_rule(category_key: str, req: CategoryRuleUpdateRequest):
        try:
            return upsert_category_rule(
                category_key=category_key,
                flow_group=req.flow_group,
                tax_group=req.tax_group,
                annual_max_dollars=req.annual_max_dollars,
                expected_version=req.expected_version,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.patch("/api/categories/{category_key:path}")
    def api_patch_category_rule(category_key: str, req: CategoryRulePatchRequest):
        try:
            updates = req.model_dump(exclude_unset=True)
            exp_ver = updates.pop("expected_version", None)
            return update_category_rule(
                category_key=category_key,
                updates=updates,
                expected_version=exp_ver,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.delete("/api/categories/{category_key:path}")
    def api_delete_category_rule(
        category_key: str,
        reassign_to: Optional[str] = None,
        expected_version: Optional[int] = Query(default=None, ge=1),
    ):
        try:
            res = delete_category_rule(
                category_key=category_key,
                reassign_to=reassign_to,
                expected_version=expected_version,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except ConflictError as exc:
            logger.warning("Conflict deleting category '%s': %s", category_key, exc)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not res["deleted"]:
            raise HTTPException(status_code=404, detail=f"Category '{category_key}' not found.")
        return res


    @app.get("/api/payee-rules")
    def api_list_payee_rules():
        db_path = _resolve_ActiveDbPath(runtime_ns)
        init_database(db_path=db_path)
        return {"rules": list_payee_rules(db_path=db_path)}


    @app.post("/api/payee-rules")
    def api_upsert_payee_rule(req: PayeeRuleUpsertRequest):
        try:
            return upsert_payee_rule(
                match_pattern=req.match_pattern,
                category=req.category,
                normalized_payee=req.normalized_payee,
                match_mode=req.match_mode,
                source=req.source,
                expected_version=req.expected_version,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except ConflictError as exc:
            logger.warning("Optimistic concurrency conflict on payee rule upsert: %s", exc)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            logger.info("Validation error on payee rule upsert: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.post("/api/payee-rules/apply")
    def api_apply_payee_rules(req: Optional[PayeeRuleApplyRequest] = Body(default=None)):
        payload = req or PayeeRuleApplyRequest()
        try:
            return apply_payee_rules_to_existing_transactions(
                rule_id=payload.rule_id,
                only_uncategorized=payload.only_uncategorized,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            logger.info("Validation error on payee rules apply: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.patch("/api/payee-rules/{rule_id}")
    def api_update_payee_rule(rule_id: int, req: PayeeRuleUpdateRequest):
        try:
            updates = req.model_dump(exclude_unset=True)
            exp_ver = updates.pop("expected_version", None)
            return update_payee_rule(
                rule_id=rule_id,
                updates=updates,
                expected_version=exp_ver,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            logger.warning("Optimistic concurrency conflict on payee rule %s: %s", rule_id, exc)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            logger.info("Validation error on payee rule %s update: %s", rule_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.delete("/api/payee-rules/{rule_id}")
    def api_delete_payee_rule(
        rule_id: int,
        expected_version: Optional[int] = Query(default=None),
    ):
        try:
            deleted = delete_payee_rule(
                rule_id=rule_id,
                expected_version=expected_version,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except ConflictError as exc:
            logger.warning("Optimistic concurrency conflict on payee rule %s delete: %s", rule_id, exc)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Payee rule {rule_id} not found.")
        return {"deleted": True, "id": rule_id}


    @app.get("/api/payees/autocomplete")
    def api_payee_autocomplete(
        q: str = Query(default=""),
        limit: int = Query(default=200, ge=1, le=200),
    ):
        db_path = _resolve_ActiveDbPath(runtime_ns)
        init_database(db_path=db_path)
        items = list_payee_autocomplete_suggestions(query=q, limit=int(limit), db_path=db_path)
        return {"suggestions": items[: int(limit)]}

    @app.post("/api/onboarding/quick-start-accounts")
    def api_quick_start_accounts(req: QuickStartAccountsRequest):
        try:
            return create_quick_start_accounts_batch(
                accounts_spec=[a.model_dump() for a in req.accounts],
                mark_onboarding_completed=req.mark_onboarding_completed,
                db_path=_resolve_ActiveDbPath(runtime_ns),
            )
        except ValueError as exc:
            logger.info("Quick-start accounts validation error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.post("/api/projections/what-if")
    def api_evaluate_projections_what_if(req: WhatIfScenarioRequest):
        db_path = _resolve_ActiveDbPath(runtime_ns)
        init_database(db_path=db_path)
        levers_dict = req.model_dump(exclude_none=True)
        is_explicit_high = levers_dict.get("dp_precision") == DP_PRECISION_HIGH
        scope_ctx = (
            progress_scope(
                "tax_projection",
                "Refining What-If tax & healthcare scenario…",
                current=1,
                total=4,
                cancellable=True,
            )
            if is_explicit_high
            else nullcontext()
        )
        try:
            with scope_ctx:
                return evaluate_what_if_scenario(
                    levers_dict,
                    db_path=db_path,
                )
        except OperationCancelledError as exc:
            logger.info("What-If scenario evaluation cancelled cooperatively: %s", exc)
            return JSONResponse(
                status_code=200,
                content={"cancelled": True},
                headers={"Cache-Control": "no-store"},
            )
        except (ValueError, InvalidInputError) as exc:
            logger.info("What-If scenario validation error: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.post("/api/projections/what-if/apply")
    def api_apply_projections_what_if(req: WhatIfCommitRequest):
        db_path = _resolve_ActiveDbPath(runtime_ns)
        init_database(db_path=db_path)
        try:
            with DB_WRITE_LOCK:
                cur_prof = get_user_profile(db_path=db_path)
                levers_dict = req.model_dump(exclude_none=True)
                exp_ver = levers_dict.pop("expected_version", None)
                levers_dict.pop("dp_precision", None)
                if exp_ver is not None and int(cur_prof.get("version", 1)) != int(exp_ver):
                    raise ConflictError(
                        f"Profile version conflict: expected {exp_ver}, found {cur_prof.get('version', 1)}."
                    )
                cf_now = compute_register_cash_flow_telemetry(db_path=db_path, profile=cur_prof)
                profile_updates, capex_spec, notes = resolve_what_if_mutations(
                    cur_prof,
                    levers_dict,
                    cash_flow=cf_now,
                    persistence_target="apply",
                )
                with get_db_connection(db_path=db_path, write=True) as conn:
                    if not profile_updates and exp_ver is not None:
                        curr_row = conn.execute("SELECT version FROM user_profile WHERE id = 1").fetchone()
                        if curr_row and int(curr_row["version"]) != int(exp_ver):
                            raise ConflictError(
                                f"Profile version conflict: expected {exp_ver}, found {curr_row['version']}."
                            )
                    updated_prof = (
                        update_user_profile(
                            profile_updates,
                            expected_version=exp_ver,
                            db_path=db_path,
                            bump_revision=False,
                            conn=conn,
                            skip_market_seed=True,
                        )
                        if profile_updates
                        else cur_prof
                    )
                    created_capex: Optional[Dict[str, Any]] = None
                    if capex_spec is not None:
                        create_capex_fn = _resolve_dep(runtime_ns, "create_capex_item", create_capex_item)
                        created_capex = create_capex_fn(
                            name=str(capex_spec["name"]),
                            origin_type="planned_future",
                            cost=float(capex_spec["cost"]),
                            start_year=int(capex_spec["start_year"]),
                            recurrence_years=0,
                            ongoing_annual_spend_delta=0.0,
                            end_year=int(capex_spec["end_year"]),
                            max_cycles=1,
                            is_retired=False,
                            notes=str(capex_spec.get("notes") or ""),
                            db_path=db_path,
                            bump_revision=False,
                            conn=conn,
                        )
                    if profile_updates or capex_spec is not None:
                        new_rev = bump_state_revision("apply_what_if", db_path=db_path, conn=conn)
                    else:
                        sys_row = conn.execute("SELECT state_revision FROM system_state WHERE id = 1").fetchone()
                        new_rev = int(sys_row["state_revision"]) if sys_row else 1
            return {
                "applied_profile_updates": profile_updates,
                "created_capex_item": created_capex,
                "persistence_notes": notes,
                "user_profile": updated_prof,
                "state_revision": new_rev,
            }
        except ConflictError as exc:
            logger.info("Optimistic concurrency conflict on What-If apply: %s", exc)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, InvalidInputError) as exc:
            logger.info("Validation error on What-If apply: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc


    @app.post("/api/projections/what-if/save-datafile")
    def api_save_what_if_as_datafile(req: WhatIfSaveDatafileRequest):
        try:
            with DB_WRITE_LOCK:
                df_before = list_datafiles()
                source_slug = str(df_before["active_slug"])
                dup_res = duplicate_datafile(
                    source_slug=source_slug,
                    new_display_name=req.new_display_name,
                    switch_to=False,
                )
                dup_slug = str(dup_res["datafile"]["slug"])
                new_db_path = Path(dup_res["datafile"]["db_path"])
                try:
                    cur_prof = get_user_profile(db_path=new_db_path)
                    levers_dict = req.model_dump(exclude_none=True)
                    levers_dict.pop("new_display_name", None)
                    levers_dict.pop("dp_precision", None)
                    cf_dup = compute_register_cash_flow_telemetry(db_path=new_db_path, profile=cur_prof)
                    profile_updates, capex_spec, notes = resolve_what_if_mutations(
                        cur_prof,
                        levers_dict,
                        cash_flow=cf_dup,
                        persistence_target="save_datafile",
                    )
                    with get_db_connection(db_path=new_db_path, write=True) as conn:
                        updated_prof = (
                            update_user_profile(
                                profile_updates,
                                db_path=new_db_path,
                                bump_revision=False,
                                conn=conn,
                                skip_market_seed=True,
                            )
                            if profile_updates
                            else cur_prof
                        )
                        created_capex: Optional[Dict[str, Any]] = None
                        if capex_spec is not None:
                            create_capex_fn = _resolve_dep(runtime_ns, "create_capex_item", create_capex_item)
                            created_capex = create_capex_fn(
                                name=str(capex_spec["name"]),
                                origin_type="planned_future",
                                cost=float(capex_spec["cost"]),
                                start_year=int(capex_spec["start_year"]),
                                recurrence_years=0,
                                ongoing_annual_spend_delta=0.0,
                                end_year=int(capex_spec["end_year"]),
                                max_cycles=1,
                                is_retired=False,
                                notes=str(capex_spec.get("notes") or ""),
                                db_path=new_db_path,
                                bump_revision=False,
                                conn=conn,
                            )
                        created_paycheck_tx = apply_what_if_paycheck_adjustment_in_conn(
                            conn,
                            levers=levers_dict,
                            cash_flow=cf_dup,
                            db_path=new_db_path,
                            profile=updated_prof,
                        )
                        if profile_updates or capex_spec is not None or created_paycheck_tx is not None:
                            bump_state_revision("save_what_if_datafile", db_path=new_db_path, conn=conn)
                    df_after = switch_datafile(dup_slug)
                except Exception:
                    if source_slug and source_slug != dup_slug:
                        try:
                            cur_active = str((get_datafiles_status_readonly().get("active_slug")) or "")
                            if cur_active == dup_slug:
                                switch_datafile(source_slug)
                        except Exception:
                            logger.warning(
                                "Failed to restore active datafile '%s' after save-datafile error.",
                                source_slug,
                            )
                    if dup_slug:
                        try:
                            delete_datafile(dup_slug)
                        except Exception:
                            logger.warning(
                                "Failed to delete orphaned datafile '%s' after save-datafile error.",
                                dup_slug,
                            )
                    raise
                dup_entry = next(
                    (f for f in df_after["files"] if f["slug"] == dup_slug),
                    dup_res["datafile"],
                )
            return {
                **df_after,
                "datafile": dup_entry,
                "source_slug": source_slug,
                "applied_profile_updates": profile_updates,
                "created_capex_item": created_capex,
                "persistence_notes": notes,
                "user_profile": updated_prof,
            }
        except (ValueError, InvalidInputError) as exc:
            logger.info("Validation error on What-If save-datafile: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "api_apply_category_consolidation": api_apply_category_consolidation,
        "api_apply_payee_rules": api_apply_payee_rules,
        "api_apply_projections_what_if": api_apply_projections_what_if,
        "api_create_category_rule": api_create_category_rule,
        "api_create_datafile": api_create_datafile,
        "api_create_saved_strategy": api_create_saved_strategy,
        "api_delete_category_rule": api_delete_category_rule,
        "api_delete_datafile": api_delete_datafile,
        "api_delete_payee_rule": api_delete_payee_rule,
        "api_delete_saved_strategy": api_delete_saved_strategy,
        "api_duplicate_datafile": api_duplicate_datafile,
        "api_evaluate_projections_what_if": api_evaluate_projections_what_if,
        "api_get_profile": api_get_profile,
        "api_get_tax_assumptions": api_get_tax_assumptions,
        "api_list_categories": api_list_categories,
        "api_list_datafiles": api_list_datafiles,
        "api_list_payee_rules": api_list_payee_rules,
        "api_list_saved_strategies": api_list_saved_strategies,
        "api_load_demo_datafile": api_load_demo_datafile,
        "api_patch_category_rule": api_patch_category_rule,
        "api_payee_autocomplete": api_payee_autocomplete,
        "api_preview_category_consolidation": api_preview_category_consolidation,
        "api_quick_start_accounts": api_quick_start_accounts,
        "api_rename_datafile": api_rename_datafile,
        "api_save_what_if_as_datafile": api_save_what_if_as_datafile,
        "api_switch_datafile": api_switch_datafile,
        "api_update_payee_rule": api_update_payee_rule,
        "api_update_profile": api_update_profile,
        "api_upsert_category_rule": api_upsert_category_rule,
        "api_upsert_payee_rule": api_upsert_payee_rule,
    }
