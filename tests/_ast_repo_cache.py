"""
Shared `mtime`- and `size`-keyed in-memory Python source and AST caches for static
architecture, cohesion, bounds, and boundary test suites.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path
from typing import Tuple, Union


@functools.lru_cache(maxsize=1024)
def _load_python_source(
    resolved_path_str: str,
    mtime_ns: int,
    file_size: int,
) -> str:
    _ = (mtime_ns, file_size)
    return Path(resolved_path_str).read_text(encoding="utf-8")


@functools.lru_cache(maxsize=1024)
def _load_and_parse_python_file(
    resolved_path_str: str,
    mtime_ns: int,
    file_size: int,
) -> Tuple[str, ast.Module]:
    source = _load_python_source(resolved_path_str, mtime_ns, file_size)
    tree = ast.parse(source, filename=resolved_path_str)
    return source, tree


def get_cached_python_source(path: Union[str, Path]) -> str:
    """
    Returns UTF-8 `source_text` for `path` without parsing an AST, memoized per worker
    by `(str(resolved_path), st_mtime_ns, st_size)`.
    """
    resolved = Path(path).resolve()
    st = resolved.stat()
    return _load_python_source(str(resolved), int(st.st_mtime_ns), int(st.st_size))


def get_cached_python_ast_and_source(path: Union[str, Path]) -> Tuple[str, ast.Module]:
    """
    Returns `(source_text, parsed_ast_module)` for `path`, memoized per worker process
    by `(str(resolved_path), st_mtime_ns, st_size)` so edits on disk invalidate automatically.
    """
    resolved = Path(path).resolve()
    st = resolved.stat()
    return _load_and_parse_python_file(str(resolved), int(st.st_mtime_ns), int(st.st_size))


def clear_python_ast_cache() -> None:
    """Clears the worker-scoped LRU caches of Python sources and parsed AST modules."""
    _load_and_parse_python_file.cache_clear()
    _load_python_source.cache_clear()
