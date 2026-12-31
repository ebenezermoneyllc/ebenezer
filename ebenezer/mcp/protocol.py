"""
Stdio JSON-RPC 2.0 Transport, Dual Input Framing & < 32 KB Response Budget Enforcer.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, BinaryIO, Callable, Dict, List, Mapping, Optional, Tuple

SUPPORTED_PROTOCOL_VERSIONS: Tuple[str, ...] = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
DEFAULT_PROTOCOL_VERSION: str = SUPPORTED_PROTOCOL_VERSIONS[0]

MAX_SERIALIZED_RESPONSE_BYTES: int = 32 * 1024 - 1  # Strict < 32,768 bytes
MAX_REQUEST_CONTENT_BYTES: int = 16 * 1024 * 1024

JSONRPC_PARSE_ERROR: int = -32700
JSONRPC_INVALID_REQUEST: int = -32600
JSONRPC_METHOD_NOT_FOUND: int = -32601
JSONRPC_INVALID_PARAMS: int = -32602
JSONRPC_INTERNAL_ERROR: int = -32603

_CONTENT_LENGTH_RE = re.compile(r"^\s*content-length\s*:\s*(\d+)\s*$", re.IGNORECASE)
_HEAVY_SECONDARY_KEYS: Tuple[str, ...] = (
    "charts",
    "sampled_dates",
    "equity_curve",
    "growth_of_10000",
    "drawdown_curve",
    "exposure_curve",
    "options",
    "sankey_by_period",
    "cash_flow_timeseries",
    "all_stages",
    "by_portfolio",
    "ticker_dollars",
    "ticker_dollars_by_bucket",
    "nominal_naive_trajectory",
    "nominal_sorr_scenarios",
    "nominal_retirement_wealth_cone",
    "nominal_naive_retirement_wealth_cone",
)
_ARRAY_TRIM_PRIORITY: Tuple[str, ...] = (
    "evaluated_cells",
    "yearly_rows",
    "trajectory_preview",
    "scenario_trajectory_real",
    "naive_trajectory",
    "trajectory",
    "nominal_trajectory",
    "nominal_naive_trajectory",
    "net_worth_history",
    "category_summary",
    "beneficiary_account_schedules",
    "recent_trades",
    "trades",
    "transactions",
    "rows",
    "matched",
    "downloaded_only",
    "user_entered_only",
    "healed_bridge_adjustments",
    "planned_adjustments",
    "positions",
    "history",
    "subtotals",
    "guides",
    "items",
    "due_capex_items",
    "accounts",
    "portfolios_comparison",
    "allocation_drift",
    "portfolios",
    "warnings",
)


class McpProtocolError(Exception):
    """Raised when an incoming stdio frame or JSON-RPC payload is malformed."""

    def __init__(self, code: int, message: str, request_id: Any = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.request_id = request_id


def _reject_non_finite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant '{token}' is not permitted.")


def serialize_jsonrpc_envelope(payload: Mapping[str, Any]) -> bytes:
    """Serializes a JSON-RPC 2.0 object to compact UTF-8 bytes without NaN/Infinity."""
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _read_exact_bytes(stream: BinaryIO, length: int) -> bytes:
    chunks: List[bytes] = []
    remaining = int(length)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise McpProtocolError(
                JSONRPC_PARSE_ERROR,
                f"Unexpected EOF while reading {length}-byte MCP Content-Length body.",
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_next_mcp_message(stream: BinaryIO) -> Optional[Dict[str, Any]]:
    """
    Reads the next JSON-RPC 2.0 request/notification from `stream`, auto-detecting
    both LSP-style `Content-Length: <N>` headers and newline-delimited JSON lines.
    Returns `None` on clean EOF.
    """
    while True:
        raw_line = stream.readline()
        if raw_line == b"":
            return None
        if not raw_line.strip():
            continue
        break

    stripped_lead = raw_line.lstrip()
    if stripped_lead.startswith((b"{", b"[")):
        body_bytes = raw_line
    else:
        content_length: Optional[int] = None
        header_line: bytes = raw_line
        while True:
            try:
                header_text = header_line.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise McpProtocolError(JSONRPC_PARSE_ERROR, f"Invalid UTF-8 in MCP header: {exc}") from exc
            m_cl = _CONTENT_LENGTH_RE.match(header_text.rstrip("\r\n"))
            if m_cl:
                content_length = int(m_cl.group(1))
            next_hdr = stream.readline()
            if next_hdr == b"":
                raise McpProtocolError(JSONRPC_PARSE_ERROR, "Unexpected EOF inside MCP headers.")
            if not next_hdr.strip():
                break
            header_line = next_hdr
        if content_length is None or content_length < 0 or content_length > MAX_REQUEST_CONTENT_BYTES:
            raise McpProtocolError(
                JSONRPC_PARSE_ERROR,
                f"Missing or invalid Content-Length header ({content_length!r}).",
            )
        body_bytes = _read_exact_bytes(stream, content_length)

    try:
        text = body_bytes.decode("utf-8", errors="strict")
        parsed = json.loads(text, parse_constant=_reject_non_finite_json)
    except (UnicodeDecodeError, ValueError) as exc:
        raise McpProtocolError(JSONRPC_PARSE_ERROR, f"Malformed JSON-RPC payload: {exc}") from exc

    if not isinstance(parsed, dict):
        raise McpProtocolError(JSONRPC_INVALID_REQUEST, "JSON-RPC payload must be an object.")
    return parsed


def write_mcp_message(stream: BinaryIO, payload: Mapping[str, Any]) -> None:
    """Emits a single newline-delimited UTF-8 JSON-RPC 2.0 frame and flushes stdout."""
    stream.write(serialize_jsonrpc_envelope(payload) + b"\n")
    stream.flush()


def _envelope_bytes_len(request_id: Any, result_obj: Mapping[str, Any]) -> int:
    return len(serialize_jsonrpc_envelope({"jsonrpc": "2.0", "id": request_id, "result": result_obj}))


def _drop_heavy_secondary_fields(node: Any) -> bool:
    changed = False
    if isinstance(node, dict):
        for k in list(node.keys()):
            if k in _HEAVY_SECONDARY_KEYS and isinstance(node[k], (list, dict)) and len(node[k]) > 0:
                node[k] = [] if isinstance(node[k], list) else {}
                changed = True
            else:
                if _drop_heavy_secondary_fields(node[k]):
                    changed = True
    elif isinstance(node, list):
        for item in node:
            if _drop_heavy_secondary_fields(item):
                changed = True
    return changed


def _trim_largest_list_for_key(node: Any, target_key: str) -> bool:
    if isinstance(node, dict):
        val = node.get(target_key)
        if isinstance(val, list) and len(val) > 0:
            keep = max(0, len(val) // 2) if len(val) > 4 else max(0, len(val) - 1)
            del val[keep:]
            return True
        for sub in node.values():
            if _trim_largest_list_for_key(sub, target_key):
                return True
    elif isinstance(node, list):
        for item in node:
            if _trim_largest_list_for_key(item, target_key):
                return True
    return False


def _trim_any_nonempty_list(node: Any) -> bool:
    best: Optional[List[Any]] = None

    def _walk(cur: Any) -> None:
        nonlocal best
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k == "columns":
                    continue
                if isinstance(v, list) and len(v) > 0:
                    if best is None or len(v) > len(best):
                        best = v
                else:
                    _walk(v)
        elif isinstance(cur, list):
            for item in cur:
                _walk(item)

    _walk(node)
    if best is None:
        return False
    keep = max(0, len(best) // 2) if len(best) > 4 else max(0, len(best) - 1)
    del best[keep:]
    return True


def _truncate_longest_string(node: Any) -> bool:
    best_parent: Optional[Dict[Any, Any]] = None
    best_key: Any = None
    best_len = 128

    def _walk(cur: Any) -> None:
        nonlocal best_parent, best_key, best_len
        if isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(v, str) and len(v) > best_len:
                    best_parent, best_key, best_len = cur, k, len(v)
                else:
                    _walk(v)
        elif isinstance(cur, list):
            for item in cur:
                _walk(item)

    _walk(node)
    if best_parent is None:
        return False
    s = best_parent[best_key]
    cut = max(32, len(s) // 2)
    best_parent[best_key] = s[:cut] + "... [truncated to 32 KB MCP budget]"
    return True


def build_budgeted_tool_result(
    request_id: Any,
    data: Mapping[str, Any],
    *,
    is_error: bool = False,
    max_total_bytes: int = MAX_SERIALIZED_RESPONSE_BYTES,
) -> Dict[str, Any]:
    """
    Serializes `data` into `content[0].text` (no duplicate `structuredContent`) and
    iteratively trims large arrays/text while preserving top-level totals until the
    FULL JSON-RPC 2.0 response envelope is strictly `< 32,768` bytes.
    """
    work: Dict[str, Any] = copy.deepcopy(dict(data))

    def _wrap(obj: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(obj, separators=(",", ":"), allow_nan=False)}],
            "isError": bool(is_error),
        }

    res = _wrap(work)
    if _envelope_bytes_len(request_id, res) <= max_total_bytes:
        return res

    if str(work.get("format") or "").startswith("ebenezer_backup_v1"):
        err_payload = {
            "error": "Backup payload exceeds 32 KB MCP response budget.",
            "error_type": "ValueError",
        }
        return {
            "content": [{"type": "text", "text": json.dumps(err_payload, separators=(",", ":"), allow_nan=False)}],
            "isError": True,
        }

    work["truncated"] = True
    work["response_budget_bytes"] = 32768
    _drop_heavy_secondary_fields(work)
    res = _wrap(work)
    if _envelope_bytes_len(request_id, res) <= max_total_bytes:
        return res

    for key in _ARRAY_TRIM_PRIORITY:
        while _envelope_bytes_len(request_id, res) > max_total_bytes:
            if not _trim_largest_list_for_key(work, key):
                break
            res = _wrap(work)
        if _envelope_bytes_len(request_id, res) <= max_total_bytes:
            return res

    while _envelope_bytes_len(request_id, res) > max_total_bytes:
        if _trim_any_nonempty_list(work) or _truncate_longest_string(work):
            res = _wrap(work)
        else:
            break

    _protected_summary_keys = (
        "truncated",
        "response_budget_bytes",
        "error",
        "datafile_slug",
        "user_profile",
        "buckets",
        "retirement_summary",
        "baseline",
        "scenario",
        "delta",
    )
    while _envelope_bytes_len(request_id, res) > max_total_bytes:
        largest_key = max(
            (k for k, v in work.items() if k not in _protected_summary_keys and isinstance(v, (dict, list)) and len(v) > 0),
            key=lambda k: len(json.dumps(work[k], separators=(",", ":"), allow_nan=False)),
            default=None,
        )
        if largest_key is None:
            largest_key = max(
                (k for k, v in work.items() if k not in ("truncated", "response_budget_bytes", "error", "datafile_slug", "user_profile") and isinstance(v, (dict, list)) and len(v) > 0),
                key=lambda k: len(json.dumps(work[k], separators=(",", ":"), allow_nan=False)),
                default=None,
            )
        if largest_key is None:
            break
        work[largest_key] = {"omitted_for_32kb_budget": True} if isinstance(work[largest_key], dict) else []
        res = _wrap(work)

    if _envelope_bytes_len(request_id, res) <= max_total_bytes:
        return res

    fallback = {
        "truncated": True,
        "response_budget_bytes": 32768,
        "error": work.get("error") if is_error else None,
        "summary": "Response trimmed to fit 32 KB MCP response budget.",
    }
    if fallback["error"] is None:
        fallback.pop("error", None)
    return _wrap(fallback)


def _truncate_text_field_for_envelope(
    request_id: Any,
    envelope_fn: Callable[[str], Dict[str, Any]],
    raw_text: str,
    max_total_bytes: int,
) -> Dict[str, Any]:
    cand = envelope_fn(raw_text)
    if _envelope_bytes_len(request_id, cand) <= max_total_bytes:
        return cand
    note = "\n\n... [truncated to fit 32 KB MCP response budget]"
    lo, hi = 0, len(raw_text)
    best = envelope_fn(note.lstrip())
    while lo <= hi:
        mid = (lo + hi) // 2
        probe = envelope_fn(raw_text[:mid] + note)
        if _envelope_bytes_len(request_id, probe) <= max_total_bytes:
            best = probe
            lo = mid + 1
        else:
            hi = mid - 1
    return best


class McpStdioDispatcher:
    """Routes JSON-RPC 2.0 MCP requests across tools, resources, and prompts."""

    def __init__(
        self,
        *,
        server_name: str,
        server_version: str,
        tool_schemas: List[Dict[str, Any]],
        tool_handlers: Mapping[str, Callable[[Dict[str, Any]], Mapping[str, Any]]],
        resource_list: List[Dict[str, Any]],
        resource_templates: List[Dict[str, Any]],
        resource_reader: Callable[[str], Tuple[str, str]],
        prompt_list: List[Dict[str, Any]],
        prompt_renderer: Callable[[str, Dict[str, Any]], Dict[str, Any]],
    ) -> None:
        self.server_name = server_name
        self.server_version = server_version
        self.tool_schemas = tool_schemas
        self.tool_handlers = tool_handlers
        self.resource_list = resource_list
        self.resource_templates = resource_templates
        self.resource_reader = resource_reader
        self.prompt_list = prompt_list
        self.prompt_renderer = prompt_renderer

    def handle_message(self, msg: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        has_id = "id" in msg
        req_id = msg.get("id")
        if msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str) or not msg["method"].strip():
            if not has_id:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": JSONRPC_INVALID_REQUEST, "message": "Invalid JSON-RPC 2.0 request."}}

        method = msg["method"].strip()
        raw_params = msg.get("params")
        if raw_params is None:
            params: Dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            if not has_id:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": JSONRPC_INVALID_PARAMS, "message": "params must be a JSON object."}}

        if not has_id:
            return None

        try:
            result = self._dispatch_method(req_id, method, params)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except McpProtocolError as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": exc.code, "message": exc.message}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": JSONRPC_INTERNAL_ERROR, "message": str(exc)}}

    def _dispatch_method(self, req_id: Any, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if method == "initialize":
            req_ver = params.get("protocolVersion")
            chosen_ver = req_ver if isinstance(req_ver, str) and req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            return {
                "protocolVersion": chosen_ver,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {"name": self.server_name, "version": self.server_version},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.tool_schemas}
        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or tool_name not in self.tool_handlers:
                raise McpProtocolError(JSONRPC_INVALID_PARAMS, f"Unknown tool '{tool_name}'.")
            raw_args = params.get("arguments")
            if raw_args is None:
                args: Dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                raise McpProtocolError(JSONRPC_INVALID_PARAMS, "tools/call arguments must be a JSON object.")
            try:
                out = self.tool_handlers[tool_name](args)
                return build_budgeted_tool_result(req_id, out, is_error=False)
            except (ValueError, TypeError, LookupError, FileNotFoundError, PermissionError) as exc:
                return build_budgeted_tool_result(
                    req_id,
                    {"error": str(exc), "error_type": type(exc).__name__, "tool": tool_name},
                    is_error=True,
                )
        if method == "resources/list":
            return {"resources": self.resource_list}
        if method == "resources/templates/list":
            return {"resourceTemplates": self.resource_templates}
        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri.strip():
                raise McpProtocolError(JSONRPC_INVALID_PARAMS, "resources/read requires a non-empty 'uri'.")
            try:
                mime_type, text = self.resource_reader(uri.strip())
            except (LookupError, KeyError, ValueError) as exc:
                raise McpProtocolError(JSONRPC_INVALID_PARAMS, str(exc)) from exc
            return _truncate_text_field_for_envelope(
                req_id,
                lambda txt: {"contents": [{"uri": uri.strip(), "mimeType": mime_type, "text": txt}]},
                text,
                MAX_SERIALIZED_RESPONSE_BYTES,
            )
        if method == "prompts/list":
            return {"prompts": self.prompt_list}
        if method == "prompts/get":
            prompt_name = params.get("name")
            if not isinstance(prompt_name, str) or not prompt_name.strip():
                raise McpProtocolError(JSONRPC_INVALID_PARAMS, "prompts/get requires a non-empty 'name'.")
            raw_pargs = params.get("arguments")
            if raw_pargs is None:
                pargs: Dict[str, Any] = {}
            elif isinstance(raw_pargs, dict):
                pargs = raw_pargs
            else:
                raise McpProtocolError(JSONRPC_INVALID_PARAMS, "prompts/get arguments must be a JSON object.")
            try:
                rendered = self.prompt_renderer(prompt_name.strip(), pargs)
            except (LookupError, KeyError, ValueError) as exc:
                raise McpProtocolError(JSONRPC_INVALID_PARAMS, str(exc)) from exc
            msgs = rendered.get("messages") or []
            if msgs and isinstance(msgs[-1], dict) and isinstance(msgs[-1].get("content"), dict):
                raw_msg_text = str(msgs[-1]["content"].get("text") or "")
                desc = str(rendered.get("description") or "")
                role = str(msgs[-1].get("role") or "user")
                return _truncate_text_field_for_envelope(
                    req_id,
                    lambda txt: {"description": desc, "messages": [{"role": role, "content": {"type": "text", "text": txt}}]},
                    raw_msg_text,
                    MAX_SERIALIZED_RESPONSE_BYTES,
                )
            return rendered
        raise McpProtocolError(JSONRPC_METHOD_NOT_FOUND, f"Method '{method}' is not supported.")

    def serve_loop(self, stdin_stream: BinaryIO, stdout_stream: BinaryIO) -> None:
        """Processes JSON-RPC requests until EOF on `stdin_stream`."""
        while True:
            try:
                msg = read_next_mcp_message(stdin_stream)
            except McpProtocolError as exc:
                write_mcp_message(
                    stdout_stream,
                    {"jsonrpc": "2.0", "id": exc.request_id, "error": {"code": exc.code, "message": exc.message}},
                )
                continue
            if msg is None:
                break
            reply = self.handle_message(msg)
            if reply is not None:
                write_mcp_message(stdout_stream, reply)
