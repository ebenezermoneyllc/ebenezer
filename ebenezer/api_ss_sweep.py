"""
Social Security Claiming Age Optimization Sweep FastAPI Routes for Ebenezer Money.

Registered onto `FastAPI` via `register_ss_sweep_routes(app, runtime_ns=...)`:
  - `GET /api/projections/ss-sweep`: Active goal, eligibility domain, and hydrated `complete`/`partial` sweeps across all 3 goals
  - `POST /api/projections/ss-sweep/stream`: Center-outward Server-Sent Events (`meta`, `cell`, `done` / `cancelled`)
  - `POST /api/projections/ss-sweep/cancel`: Sub-`150 ms` cooperative multi-process cancellation
  - `DELETE /api/projections/ss-sweep`: Deletes saved `partial`, `complete`, or `all` sweep checkpoints
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Optional

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ebenezer.config import DecumulationKeys, InvalidInputError
from ebenezer.datafile_manager import resolve_active_db_path
from ebenezer.db.connection import get_system_state, init_database
from ebenezer.db.ss_sweep_repository import delete_ss_sweep_record
from ebenezer.finance.decumulation_models import normalize_optimization_goal
from ebenezer.finance.dp_common import DP_PRECISION_STANDARD
from ebenezer.finance.ss_claiming_sweep import (
    get_ss_claiming_sweeps_overview,
    iter_ss_claiming_sweep_events,
    prepare_ss_claiming_sweep_execution,
)
from ebenezer.models import SsClaimingSweepRequest
from ebenezer.snapshot_sync import clear_dashboard_payload_cache

logger = logging.getLogger("ebenezer.ss_sweep")

__all__ = [
    "register_ss_sweep_routes",
    "request_active_ss_sweep_cancel",
]

_ACTIVE_SWEEP_LOCK = threading.Lock()
_ACTIVE_SWEEP_SESSION: Optional[Dict[str, Any]] = None


def request_active_ss_sweep_cancel() -> bool:
    """Signals cooperative cancellation on the active streaming Social Security sweep, if any."""
    with _ACTIVE_SWEEP_LOCK:
        session = _ACTIVE_SWEEP_SESSION
        if session is None:
            return False
        local_ev: threading.Event = session["local_cancel"]
        local_ev.set()
        mp_ev = session.get("mp_cancel")
        if mp_ev is not None:
            mp_ev.set()
        return True


def _resolve_dep(runtime_ns: Any, attr_name: str, default_val: Any) -> Any:
    if runtime_ns is not None and hasattr(runtime_ns, attr_name):
        return getattr(runtime_ns, attr_name)
    return default_val


def _resolve_db_path_from_ns(runtime_ns: Any) -> Path:
    if runtime_ns is not None and hasattr(runtime_ns, "_resolve_db_path"):
        return Path(getattr(runtime_ns, "_resolve_db_path")())
    resolver = _resolve_dep(runtime_ns, "resolve_active_db_path", resolve_active_db_path)
    return Path(resolver())


def _is_shutting_down(runtime_ns: Any) -> bool:
    fn = _resolve_dep(runtime_ns, "is_app_shutting_down", None)
    return bool(fn()) if callable(fn) else False


def _format_sse_frame(event_name: str, data: Dict[str, Any]) -> str:
    serialized = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return f"event: {event_name}\ndata: {serialized}\n\n"


def register_ss_sweep_routes(
    app: FastAPI,
    runtime_ns: Any = None,
) -> Dict[str, Callable[..., Any]]:
    """Mounts `/api/projections/ss-sweep*` routes onto `app`."""

    @app.get("/api/projections/ss-sweep")
    async def api_get_ss_sweeps(
        optimization_goal: Optional[str] = Query(default=None),
        retirement_planning_mode: Optional[str] = Query(default=None),
        retirement_return_basis: Optional[str] = Query(default=None),
        return_haircut: Optional[str] = Query(default=None),
    ) -> JSONResponse:
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        raw_ovr: Dict[str, Any] = {}
        if optimization_goal is not None:
            raw_ovr[DecumulationKeys.OPTIMIZATION_GOAL] = optimization_goal
        if retirement_planning_mode is not None:
            raw_ovr[DecumulationKeys.RETIREMENT_PLANNING_MODE] = retirement_planning_mode
        if retirement_return_basis is not None:
            raw_ovr[DecumulationKeys.RETIREMENT_RETURN_BASIS] = retirement_return_basis
        if return_haircut is not None:
            raw_ovr[DecumulationKeys.RETURN_HAIRCUT] = return_haircut

        def _load() -> Dict[str, Any]:
            init_fn(db_path=db_path)
            return get_ss_claiming_sweeps_overview(
                db_path=db_path,
                profile_overrides=raw_ovr or None,
            )

        try:
            payload = await asyncio.to_thread(_load)
        except (InvalidInputError, ValueError) as exc:
            logger.info("Validation error on GET /api/projections/ss-sweep: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    @app.post("/api/projections/ss-sweep/stream")
    async def api_stream_ss_sweep(
        request: Request,
        req: Optional[SsClaimingSweepRequest] = Body(default=None),
    ) -> Any:
        global _ACTIVE_SWEEP_SESSION
        body = req if req is not None else SsClaimingSweepRequest()
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        clear_cache_fn = _resolve_dep(
            runtime_ns, "clear_dashboard_payload_cache", clear_dashboard_payload_cache
        )

        local_cancel = threading.Event()
        session_entry: Dict[str, Any] = {
            "local_cancel": local_cancel,
            "mp_cancel": None,
        }
        with _ACTIVE_SWEEP_LOCK:
            if _ACTIVE_SWEEP_SESSION is not None:
                logger.info("Rejected concurrent POST /api/projections/ss-sweep/stream (409).")
                return JSONResponse(
                    status_code=409,
                    content={"detail": "A Social Security claiming age sweep is already running."},
                    headers={"Cache-Control": "no-store"},
                )
            _ACTIVE_SWEEP_SESSION = session_entry

        anchor_1 = (
            body.anchor_c1 if body.anchor_c1 is not None else body.anchor_ss_claim_age
        )
        anchor_2 = (
            body.anchor_c2
            if body.anchor_c2 is not None
            else body.anchor_spouse_ss_claim_age
        )
        toolbar_ovr: Dict[str, Any] = {}
        if body.retirement_planning_mode is not None:
            toolbar_ovr[DecumulationKeys.RETIREMENT_PLANNING_MODE] = body.retirement_planning_mode
        if body.retirement_return_basis is not None:
            toolbar_ovr[DecumulationKeys.RETIREMENT_RETURN_BASIS] = body.retirement_return_basis
        if body.return_haircut is not None:
            toolbar_ovr[DecumulationKeys.RETURN_HAIRCUT] = body.return_haircut

        def _prepare() -> Any:
            init_fn(db_path=db_path)
            return prepare_ss_claiming_sweep_execution(
                db_path=db_path,
                optimization_goal=body.optimization_goal,
                anchor_ss_claim_age=anchor_1,
                anchor_spouse_ss_claim_age=anchor_2,
                include_corner_scouts=body.include_corner_scouts,
                dp_precision=body.dp_precision or DP_PRECISION_STANDARD,
                profile_overrides=toolbar_ovr or None,
                resume=body.resume,
            )

        try:
            prepared = await asyncio.to_thread(_prepare)
        except (InvalidInputError, ValueError) as exc:
            with _ACTIVE_SWEEP_LOCK:
                if _ACTIVE_SWEEP_SESSION is session_entry:
                    _ACTIVE_SWEEP_SESSION = None
            logger.info("Rejected POST /api/projections/ss-sweep/stream (400): %s", exc)
            return JSONResponse(
                status_code=400,
                content={"detail": str(exc)},
                headers={"Cache-Control": "no-store"},
            )
        except BaseException:
            with _ACTIVE_SWEEP_LOCK:
                if _ACTIVE_SWEEP_SESSION is session_entry:
                    _ACTIVE_SWEEP_SESSION = None
            raise

        loop = asyncio.get_running_loop()
        event_queue: asyncio.Queue[Any] = asyncio.Queue()
        sentinel = object()

        def _bind_mp_cancel(mp_ev: Any) -> None:
            with _ACTIVE_SWEEP_LOCK:
                session_entry["mp_cancel"] = mp_ev
                if local_cancel.is_set():
                    mp_ev.set()

        def _signal_session_cancel() -> None:
            local_cancel.set()
            with _ACTIVE_SWEEP_LOCK:
                mp_ev = session_entry.get("mp_cancel")
            if mp_ev is not None:
                mp_ev.set()

        def _producer_worker() -> None:
            try:
                for ev_name, ev_data in iter_ss_claiming_sweep_events(
                    prepared,
                    persist=True,
                    local_cancel_event=local_cancel,
                    on_mp_cancel_event_ready=_bind_mp_cancel,
                ):
                    if ev_name in ("done", "cancelled"):
                        clear_cache_fn()
                    loop.call_soon_threadsafe(event_queue.put_nowait, (ev_name, ev_data))
            except BaseException as exc:
                loop.call_soon_threadsafe(event_queue.put_nowait, exc)
            finally:
                with _ACTIVE_SWEEP_LOCK:
                    global _ACTIVE_SWEEP_SESSION
                    if _ACTIVE_SWEEP_SESSION is session_entry:
                        _ACTIVE_SWEEP_SESSION = None
                loop.call_soon_threadsafe(event_queue.put_nowait, sentinel)

        worker_thread = threading.Thread(
            target=_producer_worker,
            name="ebenezer-ss-sweep-sse",
            daemon=True,
        )
        worker_thread.start()

        async def _sse_generator() -> Any:
            try:
                while True:
                    if _is_shutting_down(runtime_ns) or await request.is_disconnected():
                        _signal_session_cancel()
                    try:
                        item = await asyncio.wait_for(event_queue.get(), timeout=0.08)
                    except asyncio.TimeoutError:
                        continue
                    if item is sentinel:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    ev_name, ev_payload = item
                    if not await request.is_disconnected():
                        yield _format_sse_frame(ev_name, ev_payload)
            finally:
                _signal_session_cancel()
                await asyncio.to_thread(worker_thread.join, 5.0)
                with _ACTIVE_SWEEP_LOCK:
                    global _ACTIVE_SWEEP_SESSION
                    if _ACTIVE_SWEEP_SESSION is session_entry:
                        _ACTIVE_SWEEP_SESSION = None

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/projections/ss-sweep/cancel")
    async def api_cancel_ss_sweep() -> JSONResponse:
        cancelled = request_active_ss_sweep_cancel()
        return JSONResponse(
            content={"cancelled": bool(cancelled)},
            headers={"Cache-Control": "no-store"},
        )

    @app.delete("/api/projections/ss-sweep")
    async def api_delete_ss_sweep(
        optimization_goal: Optional[str] = Query(default=None),
        status: str = Query(default="all"),
    ) -> JSONResponse:
        db_path = _resolve_db_path_from_ns(runtime_ns)
        init_fn = _resolve_dep(runtime_ns, "init_database", init_database)
        sys_state_fn = _resolve_dep(runtime_ns, "get_system_state", get_system_state)
        clear_cache_fn = _resolve_dep(
            runtime_ns, "clear_dashboard_payload_cache", clear_dashboard_payload_cache
        )
        try:
            clean_goal = (
                normalize_optimization_goal(optimization_goal, strict=True)
                if optimization_goal is not None
                else None
            )
            clean_status = str(status or "all").strip().lower()
            if clean_status not in ("partial", "complete", "all"):
                raise ValueError("status must be 'partial', 'complete', or 'all'.")
        except (InvalidInputError, ValueError) as exc:
            logger.info("Validation error on DELETE /api/projections/ss-sweep: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _exec_delete() -> Dict[str, Any]:
            init_fn(db_path=db_path)
            deleted = delete_ss_sweep_record(
                optimization_goal=clean_goal,
                status=clean_status,
                bump_revision=True,
                db_path=db_path,
            )
            if deleted:
                clear_cache_fn()
            rev_now = int(sys_state_fn(db_path=db_path)["state_revision"])
            return {
                "deleted": bool(deleted),
                "optimization_goal": clean_goal,
                "status": clean_status,
                "state_revision": rev_now,
            }

        payload = await asyncio.to_thread(_exec_delete)
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    return {
        "api_get_ss_sweeps": api_get_ss_sweeps,
        "api_stream_ss_sweep": api_stream_ss_sweep,
        "api_cancel_ss_sweep": api_cancel_ss_sweep,
        "api_delete_ss_sweep": api_delete_ss_sweep,
    }
