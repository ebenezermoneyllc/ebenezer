"""
Thread-safe, lock-free-fast-path in-memory operation progress tracker for Ebenezer Money.

Provides nested `progress_scope(...)` tracking and row-throttled `ProgressThrottler`
updates for multi-second archive/statement imports, market price & security profile
downloads, and portfolio/tax projection rebuilds. Zero SQLite reads/writes and zero
`DB_WRITE_LOCK` contention so `async def GET /api/progress` responds in sub-millisecond
time on the single-worker asyncio loop.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

class OperationCancelledError(RuntimeError):
    """Raised when an in-flight cancellable progress scope or superseded prewarm aborts cooperatively."""


_PROGRESS_LOCK = threading.RLock()
_SCOPE_STACK: List[Dict[str, Any]] = []
_PROGRESS_LISTENERS: List[Callable[[Dict[str, Any]], None]] = []
_THREAD_STATE = threading.local()
_NEXT_SCOPE_ID: int = 1
_SEQ: int = 0


def _get_thread_scope_stack() -> List[Dict[str, Any]]:
    stack = getattr(_THREAD_STATE, "scope_stack", None)
    if stack is None:
        stack = []
        _THREAD_STATE.scope_stack = stack
    return stack


def _get_thread_cancel_frames() -> List[tuple[Optional[Callable[[], None]], bool]]:
    frames = getattr(_THREAD_STATE, "cancel_frames", None)
    if frames is None:
        frames = []
        _THREAD_STATE.cancel_frames = frames
    return frames


def _notify_listeners_unlocked() -> None:
    if not _PROGRESS_LISTENERS:
        return
    snap = get_progress_snapshot()
    for listener in list(_PROGRESS_LISTENERS):
        listener(snap)


def _clamp_progress_counts(
    current: Optional[int],
    total: Optional[int],
) -> tuple[Optional[int], Optional[int], Optional[float], bool]:
    norm_total: Optional[int] = None
    if total is not None and not isinstance(total, bool):
        t_int = int(total)
        if t_int > 0:
            norm_total = t_int

    norm_current: Optional[int] = None
    if current is not None and not isinstance(current, bool):
        c_int = max(0, int(current))
        norm_current = min(c_int, norm_total) if norm_total is not None else c_int

    if norm_current is not None and norm_total is not None and norm_total > 0:
        pct = round((norm_current / float(norm_total)) * 100.0, 1)
        return norm_current, norm_total, pct, False
    return norm_current, norm_total, None, True


@contextmanager
def progress_scope(
    phase: str,
    message: str,
    *,
    current: Optional[int] = None,
    total: Optional[int] = None,
    cancellable: bool = False,
) -> Iterator[int]:
    """
    Pushes an active progress scope onto the in-memory stack and guarantees removal
    on exit (including on raised exceptions). Supports nested sub-operations cleanly,
    inheriting active cooperative cancellation state across same-thread nested scopes.
    """
    global _NEXT_SCOPE_ID, _SEQ
    clean_phase = str(phase or "working").strip() or "working"
    clean_msg = str(message or "Working…").strip() or "Working…"
    now_ts = round(time.time(), 3)
    thread_scopes = _get_thread_scope_stack()
    parent_thread_scope = thread_scopes[-1] if thread_scopes else None
    inherited_event: Optional[threading.Event] = (
        parent_thread_scope.get("cancel_event")
        if (parent_thread_scope is not None and parent_thread_scope.get("cancellable"))
        else None
    )
    eff_cancellable = bool(cancellable or inherited_event is not None)
    cancel_event: Optional[threading.Event] = (
        (inherited_event if inherited_event is not None else threading.Event())
        if eff_cancellable
        else None
    )

    with _PROGRESS_LOCK:
        scope_id = _NEXT_SCOPE_ID
        _NEXT_SCOPE_ID += 1
        _SEQ += 1
        scope_entry: Dict[str, Any] = {
            "scope_id": scope_id,
            "phase": clean_phase,
            "message": clean_msg,
            "current": current,
            "total": total,
            "cancellable": eff_cancellable,
            "cancel_requested": bool(cancel_event is not None and cancel_event.is_set()),
            "cancel_event": cancel_event,
            "started_at": _SCOPE_STACK[0]["started_at"] if _SCOPE_STACK else now_ts,
            "updated_at": now_ts,
        }
        _SCOPE_STACK.append(scope_entry)
        thread_scopes.append(scope_entry)
        _notify_listeners_unlocked()

    try:
        yield scope_id
    finally:
        for t_idx in range(len(thread_scopes) - 1, -1, -1):
            if thread_scopes[t_idx]["scope_id"] == scope_id:
                thread_scopes.pop(t_idx)
                break
        with _PROGRESS_LOCK:
            idx_to_remove: Optional[int] = None
            for idx in range(len(_SCOPE_STACK) - 1, -1, -1):
                if _SCOPE_STACK[idx]["scope_id"] == scope_id:
                    idx_to_remove = idx
                    break
            if idx_to_remove is not None:
                _SCOPE_STACK.pop(idx_to_remove)
                _SEQ += 1
                if _SCOPE_STACK:
                    _SCOPE_STACK[-1]["updated_at"] = round(time.time(), 3)


def update_progress(
    message: Optional[str] = None,
    *,
    current: Optional[int] = None,
    total: Optional[int] = None,
    phase: Optional[str] = None,
    indeterminate: bool = False,
) -> None:
    """
    Updates the innermost active `progress_scope`. Safe no-op when no scope is active
    so helper functions never leave orphaned busy states behind.
    """
    global _SEQ
    with _PROGRESS_LOCK:
        if not _SCOPE_STACK:
            return
        top = _SCOPE_STACK[-1]
        if phase is not None:
            clean_phase = str(phase).strip()
            if clean_phase:
                top["phase"] = clean_phase
        if message is not None:
            clean_msg = str(message).strip()
            if clean_msg:
                top["message"] = clean_msg
        if indeterminate:
            top["current"] = None
            top["total"] = None
        else:
            if total is not None:
                top["total"] = total
            if current is not None:
                top["current"] = current
        top["updated_at"] = round(time.time(), 3)
        _SEQ += 1
        _notify_listeners_unlocked()


def get_progress_snapshot() -> Dict[str, Any]:
    """Returns a JSON-serializable snapshot of the current operation progress."""
    with _PROGRESS_LOCK:
        seq_val = _SEQ
        if not _SCOPE_STACK:
            return {
                "active": False,
                "seq": seq_val,
                "phase": "",
                "message": "",
                "current": None,
                "total": None,
                "percent": None,
                "indeterminate": True,
                "cancellable": False,
                "cancel_requested": False,
                "started_at": None,
                "updated_at": None,
            }
        top = _SCOPE_STACK[-1]
        cur, tot, pct, is_indet = _clamp_progress_counts(top.get("current"), top.get("total"))
        top_event: Optional[threading.Event] = top.get("cancel_event")
        is_cancellable = bool(top.get("cancellable", False))
        is_cancel_req = bool(
            (top_event is not None and top_event.is_set()) or top.get("cancel_requested", False)
        )
        return {
            "active": True,
            "seq": seq_val,
            "phase": str(top["phase"]),
            "message": str(top["message"]),
            "current": cur,
            "total": tot,
            "percent": pct,
            "indeterminate": is_indet,
            "cancellable": is_cancellable,
            "cancel_requested": is_cancel_req,
            "started_at": top["started_at"],
            "updated_at": top["updated_at"],
        }


def request_progress_cancel() -> bool:
    """
    Signals cooperative cancellation on any active cancellable progress scope(s).
    Returns True if at least one active cancellable scope was signalled, else False.
    """
    global _SEQ
    with _PROGRESS_LOCK:
        signalled = False
        now_ts = round(time.time(), 3)
        for scope in _SCOPE_STACK:
            if scope.get("cancellable"):
                scope["cancel_requested"] = True
                scope["updated_at"] = now_ts
                ev: Optional[threading.Event] = scope.get("cancel_event")
                if ev is not None:
                    ev.set()
                signalled = True
        if signalled:
            _SEQ += 1
            _notify_listeners_unlocked()
        return signalled


def is_progress_cancelled() -> bool:
    """Fast O(1) lock-free thread-local check returning True if the current thread's scope was cancelled."""
    thread_scopes = getattr(_THREAD_STATE, "scope_stack", None)
    if not thread_scopes:
        return False
    for scope in thread_scopes:
        ev: Optional[threading.Event] = scope.get("cancel_event")
        if ev is not None and ev.is_set():
            return True
    return False


@contextmanager
def cancellation_scope(
    cancel_check: Optional[Callable[[], None]] = None,
    *,
    emit_dp_progress: bool = False,
) -> Iterator[None]:
    """
    Binds an optional thread-local cooperative cancellation callback (such as background
    prewarm `state_revision` supersession) and per-age DP progress flag without passing
    unhashable callables through LRU cache signatures.
    """
    frames = _get_thread_cancel_frames()
    frames.append((cancel_check, bool(emit_dp_progress)))
    try:
        yield
    finally:
        if frames:
            frames.pop()


def is_dp_progress_enabled() -> bool:
    """Returns True when the current worker thread is inside a `cancellation_scope(emit_dp_progress=True)`."""
    frames = getattr(_THREAD_STATE, "cancel_frames", None)
    if not frames:
        return False
    return any(frame[1] for frame in frames)


def check_progress_cancelled() -> None:
    """
    Raises `OperationCancelledError` (or any exception raised by an active `cancellation_scope`
    callback) when the current worker thread's active scope has been cancelled or superseded.
    """
    if is_progress_cancelled():
        raise OperationCancelledError("Operation cancelled.")
    frames = getattr(_THREAD_STATE, "cancel_frames", None)
    if frames:
        for cb, _emit in tuple(frames):
            if cb is not None:
                cb()


def reset_progress_tracker() -> None:
    """Clears any active progress scopes and listeners (used by hermetic test fixtures)."""
    global _SEQ
    thread_scopes = getattr(_THREAD_STATE, "scope_stack", None)
    if thread_scopes is not None:
        thread_scopes.clear()
    cancel_frames = getattr(_THREAD_STATE, "cancel_frames", None)
    if cancel_frames is not None:
        cancel_frames.clear()
    with _PROGRESS_LOCK:
        _SCOPE_STACK.clear()
        _PROGRESS_LISTENERS.clear()
        _SEQ += 1


class ProgressThrottler:
    """
    Row-count and optional monotonic-interval throttler for tight import/parsing loops.

    Evaluates an integer modulo check before touching `time.monotonic()` or `_PROGRESS_LOCK`,
    emitting updates at `current == 1`, every `every_n` items, and `current == total`.
    """

    __slots__ = ("every_n", "min_interval_sec", "_last_emit_mono")

    def __init__(self, every_n: int = 250, min_interval_sec: float = 0.0) -> None:
        self.every_n = max(1, int(every_n))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._last_emit_mono: float = 0.0

    def tick(
        self,
        current: int,
        total: Optional[int],
        message_fn: Callable[[int, Optional[int]], str],
        *,
        phase: Optional[str] = None,
    ) -> None:
        is_boundary = current <= 1 or (total is not None and total > 0 and current >= total)
        if not is_boundary and (current % self.every_n) != 0:
            return
        if self.min_interval_sec > 0.0 and not is_boundary:
            now_mono = time.monotonic()
            if (now_mono - self._last_emit_mono) < self.min_interval_sec:
                return
            self._last_emit_mono = now_mono
        update_progress(
            message_fn(current, total),
            current=current,
            total=total,
            phase=phase,
        )
