"""
Local Stdio MCP Server Entrypoint for Ebenezer Money.

Isolates `sys.stdout` strictly to newline-delimited UTF-8 JSON-RPC 2.0 responses,
routes all diagnostic logs to `sys.stderr` / `ebenezer.log`, and enters read-only
SQLite enforcement (`mcp_readonly_scope`) for the server lifetime.
"""

from __future__ import annotations

import logging
import sys
from typing import BinaryIO, Dict, List, Optional, Tuple

from ebenezer.config import APP_NAME, APP_VERSION, get_default_data_dir
from ebenezer.datafile_manager import DATAFILES_SUBDIR, resolve_active_db_path
from ebenezer.db.connection import mcp_first_boot_scope, mcp_readonly_scope
from ebenezer.logging_setup import (
    configure_diagnostic_logging,
    install_credential_redacting_filters,
    prune_broken_null_stream_handlers,
)
from ebenezer.mcp.protocol import McpStdioDispatcher
from ebenezer.mcp.resources_and_prompts import (
    get_mcp_prompt,
    list_mcp_prompts,
    list_mcp_resource_templates,
    list_mcp_resources,
    read_mcp_resource,
)
from ebenezer.mcp.schemas import McpContext
from ebenezer.mcp.tools_import_assist import (
    IMPORT_TOOL_SCHEMAS,
    build_import_tool_handlers,
)
from ebenezer.mcp.tools_read import READ_TOOL_SCHEMAS, build_read_tool_handlers
from ebenezer.mcp.tools_simulate_and_clone import (
    SIMULATE_TOOL_SCHEMAS,
    build_simulate_tool_handlers,
)


def _repoint_stdout_log_handlers(
    orig_stdout: object,
    target_stream: object,
) -> List[Tuple[logging.StreamHandler, object]]:
    repointed: List[Tuple[logging.StreamHandler, object]] = []
    seen_handlers: set[int] = set()
    loggers: List[logging.Logger] = [logging.getLogger()]
    for maybe_logger in logging.Logger.manager.loggerDict.values():
        if isinstance(maybe_logger, logging.Logger):
            loggers.append(maybe_logger)
    for lgr in loggers:
        for handler in list(lgr.handlers):
            hid = id(handler)
            if hid in seen_handlers:
                continue
            seen_handlers.add(hid)
            if isinstance(handler, logging.StreamHandler) and handler.stream is orig_stdout:
                repointed.append((handler, handler.stream))
                handler.setStream(target_stream)
    return repointed


def _ensure_first_boot_datafile_if_empty() -> None:
    files_dir = (get_default_data_dir() / DATAFILES_SUBDIR).resolve(strict=False)
    has_db = False
    if files_dir.is_dir():
        has_db = any(
            p.is_file() and p.stat().st_size > 0
            for p in files_dir.glob("*.db")
        )
    if not has_db:
        with mcp_first_boot_scope():
            resolve_active_db_path()


def run_mcp_stdio_server(
    *,
    redact_details: bool = False,
    stdin_stream: Optional[BinaryIO] = None,
    stdout_stream: Optional[BinaryIO] = None,
) -> int:
    """
    Runs the local Ebenezer Money MCP server over stdio until EOF on `stdin_stream`.
    """
    orig_stdout = sys.stdout
    raw_stdin = stdin_stream if stdin_stream is not None else sys.stdin.buffer
    raw_stdout = stdout_stream if stdout_stream is not None else orig_stdout.buffer

    repointed: List[Tuple[logging.StreamHandler, object]] = []
    sys.stdout = sys.stderr
    try:
        repointed.extend(_repoint_stdout_log_handlers(orig_stdout, sys.stderr))
        configure_diagnostic_logging(strict=False)
        install_credential_redacting_filters()
        prune_broken_null_stream_handlers()
        repointed.extend(_repoint_stdout_log_handlers(orig_stdout, sys.stderr))

        with mcp_readonly_scope(True):
            _ensure_first_boot_datafile_if_empty()
            ctx = McpContext(redact_details=bool(redact_details))
            tool_schemas: List[Dict[str, object]] = [
                *READ_TOOL_SCHEMAS,
                *SIMULATE_TOOL_SCHEMAS,
                *IMPORT_TOOL_SCHEMAS,
            ]
            tool_handlers = {
                **build_read_tool_handlers(ctx),
                **build_simulate_tool_handlers(ctx),
                **build_import_tool_handlers(ctx),
            }
            dispatcher = McpStdioDispatcher(
                server_name=APP_NAME,
                server_version=APP_VERSION,
                tool_schemas=tool_schemas,
                tool_handlers=tool_handlers,
                resource_list=list_mcp_resources(),
                resource_templates=list_mcp_resource_templates(),
                resource_reader=read_mcp_resource,
                prompt_list=list_mcp_prompts(),
                prompt_renderer=get_mcp_prompt,
            )
            dispatcher.serve_loop(raw_stdin, raw_stdout)
    finally:
        for handler, prev_stream in repointed:
            handler.setStream(prev_stream)
        sys.stdout = orig_stdout
    return 0
