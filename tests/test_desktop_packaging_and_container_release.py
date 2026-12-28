"""
Hermetic Unit & Integration Oracles for Container Release & Runtime Isolation:
  1. `docker-compose.yml` loopback default (`${HOST:-127.0.0.1}:${PORT:-8080}:8080`) &
     multi-datafile `<data_dir>/files/*.db` runtime behavior without `EBENEZER_DB_PATH`.
  2. `Dockerfile` Stage 2 non-root `ebenezer` user, `--workers 1 --no-proxy-headers`,
     and live subprocess execution of the parsed stdlib Python `HEALTHCHECK` probe.
  3. Zero desktop-bundler (`pyinstaller`, `dmgbuild`) leakage into `pyproject.toml`,
     `requirements.lock`, or `ebenezer/*`, plus container test routing.
"""

from __future__ import annotations

import ast
import http.server
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import tomllib
from typing import Any, Dict, List, Optional, Tuple

import pytest

from scripts.run_affected_tests import select_affected_tests
from ebenezer import __version__ as APP_VERSION
from ebenezer import desktop
from ebenezer.datafile_manager import (
    create_datafile,
    resolve_active_db_path,
    switch_datafile,
)
from ebenezer.secrets_store import get_network_access_credentials_record

REPO_ROOT = Path(__file__).resolve().parent.parent


def _strip_yaml_quotes(val: str) -> Any:
    s = val.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s == "true":
        return True
    if s == "false":
        return False
    return s


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """
    Minimal deterministic indentation-aware YAML subset parser for `docker-compose.yml`
    (handles mappings, sequences, and `|` blocks using strictly stdlib Python without PyYAML).
    """
    raw_lines = text.splitlines()

    def _parse_block(start: int, base_indent: int) -> Tuple[Any, int]:
        pos = start
        while pos < len(raw_lines) and (not raw_lines[pos].strip() or raw_lines[pos].lstrip(" ").startswith("#")):
            pos += 1
        if pos >= len(raw_lines):
            return {}, pos
        first_indent = len(raw_lines[pos]) - len(raw_lines[pos].lstrip(" "))
        is_list = raw_lines[pos].lstrip(" ").startswith("- ")

        if is_list:
            items: List[Any] = []
            while pos < len(raw_lines):
                if not raw_lines[pos].strip() or raw_lines[pos].lstrip(" ").startswith("#"):
                    pos += 1
                    continue
                cur_indent = len(raw_lines[pos]) - len(raw_lines[pos].lstrip(" "))
                if cur_indent < base_indent:
                    break
                cur_s = raw_lines[pos].lstrip(" ")
                if cur_indent != first_indent or not cur_s.startswith("- "):
                    break
                rest = cur_s[2:].strip()
                pos += 1
                if not rest.startswith(('"', "'")) and (": " in rest or rest.endswith(":")):
                    k_raw, _, v_raw = rest.partition(":")
                    entry: Dict[str, Any] = {}
                    k = k_raw.strip()
                    v_clean = v_raw.strip()
                    if v_clean == "|":
                        blk, pos = _read_literal_block(pos, cur_indent + 2)
                        entry[k] = blk
                    elif v_clean == "":
                        sub_val, pos = _parse_block(pos, cur_indent + 2)
                        entry[k] = sub_val
                    else:
                        entry[k] = _strip_yaml_quotes(v_clean)
                    while pos < len(raw_lines):
                        if not raw_lines[pos].strip() or raw_lines[pos].lstrip(" ").startswith("#"):
                            pos += 1
                            continue
                        sub_indent = len(raw_lines[pos]) - len(raw_lines[pos].lstrip(" "))
                        if sub_indent <= cur_indent:
                            break
                        sub_s = raw_lines[pos].lstrip(" ")
                        if sub_s.startswith("- "):
                            break
                        sk, _, sv = sub_s.partition(":")
                        sk = sk.strip()
                        sv_clean = sv.strip()
                        pos += 1
                        if sv_clean == "|":
                            entry[sk], pos = _read_literal_block(pos, sub_indent + 1)
                        elif sv_clean == "":
                            entry[sk], pos = _parse_block(pos, sub_indent + 1)
                        else:
                            entry[sk] = _strip_yaml_quotes(sv_clean)
                    items.append(entry)
                else:
                    items.append(_strip_yaml_quotes(rest))
            return items, pos

        mapping: Dict[str, Any] = {}
        while pos < len(raw_lines):
            if not raw_lines[pos].strip() or raw_lines[pos].lstrip(" ").startswith("#"):
                pos += 1
                continue
            cur_indent = len(raw_lines[pos]) - len(raw_lines[pos].lstrip(" "))
            if cur_indent < base_indent:
                break
            if cur_indent > first_indent:
                break
            cur_s = raw_lines[pos].lstrip(" ")
            k_raw, sep, v_raw = cur_s.partition(":")
            if not sep:
                pos += 1
                continue
            key = k_raw.strip()
            val_clean = v_raw.strip()
            pos += 1
            if val_clean == "|":
                mapping[key], pos = _read_literal_block(pos, cur_indent + 1)
            elif val_clean == "":
                peek = pos
                while peek < len(raw_lines) and (not raw_lines[peek].strip() or raw_lines[peek].lstrip(" ").startswith("#")):
                    peek += 1
                if peek < len(raw_lines):
                    nxt_indent = len(raw_lines[peek]) - len(raw_lines[peek].lstrip(" "))
                    if nxt_indent > cur_indent or (
                        nxt_indent == cur_indent and raw_lines[peek].lstrip(" ").startswith("- ")
                    ):
                        mapping[key], pos = _parse_block(peek, nxt_indent)
                    else:
                        mapping[key] = {}
                else:
                    mapping[key] = {}
            else:
                mapping[key] = _strip_yaml_quotes(val_clean)
        return mapping, pos

    def _read_literal_block(start: int, min_indent: int) -> Tuple[str, int]:
        pos = start
        blk_lines: List[str] = []
        block_indent: Optional[int] = None
        while pos < len(raw_lines):
            ln = raw_lines[pos]
            if not ln.strip():
                blk_lines.append("")
                pos += 1
                continue
            ind = len(ln) - len(ln.lstrip(" "))
            if ind < min_indent:
                break
            if block_indent is None:
                block_indent = ind
            blk_lines.append(ln[min(block_indent, ind) :])
            pos += 1
        return "\n".join(blk_lines).rstrip("\n"), pos

    parsed, _ = _parse_block(0, 0)
    assert isinstance(parsed, dict)
    return parsed


def _expand_compose_env_expr(template: str, env_map: Dict[str, str]) -> str:
    """Expands Docker Compose `${VAR:-default}` expressions cleanly."""
    pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}")

    def _repl(match: re.Match[str]) -> str:
        var_name, default_val = match.group(1), match.group(2)
        val = env_map.get(var_name, "")
        return val if val else default_val

    return pattern.sub(_repl, template)


def _parse_dockerfile_stages(dockerfile_text: str) -> List[Dict[str, Any]]:
    """Parses a Dockerfile into ordered multi-stage instruction AST records."""
    logical_lines: List[str] = []
    buf = ""
    for raw in dockerfile_text.splitlines():
        s = raw.strip()
        if not buf and (not s or s.startswith("#")):
            continue
        if s.endswith("\\"):
            buf += s[:-1].rstrip() + " "
        else:
            logical_lines.append((buf + s).strip())
            buf = ""
    if buf.strip():
        logical_lines.append(buf.strip())

    stages: List[Dict[str, Any]] = []
    cur_stage: Optional[Dict[str, Any]] = None
    for line in logical_lines:
        parts = line.split(None, 1)
        instr = parts[0].upper()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if instr == "FROM":
            alias = ""
            m_as = re.search(r"\bAS\s+([A-Za-z0-9_.-]+)$", arg, re.IGNORECASE)
            if m_as:
                alias = m_as.group(1)
            cur_stage = {"from": arg, "alias": alias, "instructions": []}
            stages.append(cur_stage)
        elif cur_stage is not None:
            cur_stage["instructions"].append((instr, arg))
    return stages


# ---------------------------------------------------------------------------
# 1. Docker Compose & Multi-Datafile Container Behavior
# ---------------------------------------------------------------------------


def test_docker_compose_loopback_default_and_multi_datafile_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose_path = REPO_ROOT / "docker-compose.yml"
    assert compose_path.is_file()
    parsed = _parse_simple_yaml(compose_path.read_text(encoding="utf-8"))
    svc = parsed["services"]["ebenezer"]
    assert svc["image"] == "ghcr.io/ebenezermoneyllc/ebenezer:latest"
    assert "build" not in svc
    assert isinstance(svc["volumes"], list) and "ebenezer_data:/data" in svc["volumes"]
    assert isinstance(parsed.get("volumes"), dict) and "ebenezer_data" in parsed["volumes"]

    ports = svc["ports"]
    assert isinstance(ports, list) and len(ports) == 1
    port_spec = str(ports[0])
    assert _expand_compose_env_expr(port_spec, {}) == "127.0.0.1:8080:8080"
    assert _expand_compose_env_expr(port_spec, {"HOST": "100.64.0.12", "PORT": "9090"}) == "100.64.0.12:9090:8080"

    env_list = svc["environment"]
    assert isinstance(env_list, list)
    env_dict: Dict[str, str] = {}
    for item in env_list:
        k, _, v = str(item).partition("=")
        env_dict[k.strip()] = v.strip()

    assert env_dict.get("EBENEZER_DATA_DIR") == "/data"
    assert "EBENEZER_DB_PATH" not in env_dict, (
        "docker-compose.yml must omit EBENEZER_DB_PATH so multi-datafile /data/files/*.db works."
    )

    container_data = tmp_path / "container_data"
    container_data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(container_data))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)
    monkeypatch.setenv("EBENEZER_OFFLINE_MARKET_DATA", "1")
    monkeypatch.setenv("EBENEZER_OFFLINE_EOD_PATH", "")

    default_db = resolve_active_db_path()
    assert default_db == container_data / "files" / "my_household.db"

    created = create_datafile("Retirement Scenario B")
    second_slug = str(created["datafile"]["slug"])
    assert second_slug == "retirement_scenario_b"
    assert str(created["active_slug"]) == second_slug
    assert (container_data / "files" / f"{second_slug}.db").is_file()

    switch_datafile("my_household")
    assert resolve_active_db_path() == container_data / "files" / "my_household.db"
    switch_datafile(second_slug)
    assert resolve_active_db_path() == container_data / "files" / f"{second_slug}.db"


# ---------------------------------------------------------------------------
# 2. Dockerfile Stage 2 Non-Root Hardening & Live HEALTHCHECK Subprocess Oracle
# ---------------------------------------------------------------------------


def test_dockerfile_non_root_runtime_and_live_healthcheck_execution() -> None:
    dockerfile_path = REPO_ROOT / "Dockerfile"
    stages = _parse_dockerfile_stages(dockerfile_path.read_text(encoding="utf-8"))
    assert len(stages) == 2
    assert stages[0]["alias"] == "builder"
    runtime_stage = stages[1]
    assert runtime_stage["alias"] == "runtime"

    instrs = runtime_stage["instructions"]
    label_map: Dict[str, str] = {}
    for op, arg in instrs:
        if op == "LABEL":
            for tok in shlex.split(arg):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    label_map[k] = v
    assert label_map.get("org.opencontainers.image.title") == "Ebenezer Money"
    assert label_map.get("org.opencontainers.image.url") == "https://ebenezermoney.com/"
    assert label_map.get("org.opencontainers.image.source") == "https://github.com/ebenezermoneyllc/ebenezer"
    assert label_map.get("org.opencontainers.image.vendor") == "Ebenezer Money LLC"
    assert label_map.get("org.opencontainers.image.licenses") == "FSL-1.1-ALv2"
    assert label_map.get("io.modelcontextprotocol.server.name") == "io.github.ebenezermoneyllc/ebenezer"
    assert ("COPY", "docs ./docs") in instrs

    user_vals = [arg for op, arg in instrs if op == "USER"]
    assert len(user_vals) == 1
    user_spec = user_vals[0].strip()
    assert user_spec.lower() not in {"root", "0", "0:0"}
    assert user_spec.startswith("ebenezer")

    env_map: Dict[str, str] = {}
    for op, arg in instrs:
        if op == "ENV":
            for tok in shlex.split(arg):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    env_map[k] = v
    assert "PYTHONOPTIMIZE" not in env_map
    assert env_map.get("EBENEZER_DATA_DIR") == "/data"
    assert "EBENEZER_DB_PATH" not in env_map
    builder_runs = "\n".join(arg for op, arg in stages[0]["instructions"] if op == "RUN")
    assert "compileall" not in builder_runs
    assert "-delete" not in builder_runs

    cmd_vals = [arg for op, arg in instrs if op == "CMD"]
    assert len(cmd_vals) == 1
    cmd_argv = json.loads(cmd_vals[0])
    assert cmd_argv[0] == "uvicorn"
    assert "--workers" in cmd_argv and cmd_argv[cmd_argv.index("--workers") + 1] == "1"
    assert "--no-proxy-headers" in cmd_argv

    hc_vals = [arg for op, arg in instrs if op == "HEALTHCHECK"]
    assert len(hc_vals) == 1
    hc_raw = hc_vals[0]
    m_hc_cmd = re.search(r"\bCMD\s+(\[.*\])$", hc_raw)
    assert m_hc_cmd is not None, f"HEALTHCHECK must use JSON exec-form CMD array: {hc_raw!r}"
    hc_argv = json.loads(m_hc_cmd.group(1))
    assert len(hc_argv) == 3 and hc_argv[1] == "-c"
    hc_script = str(hc_argv[2])
    assert "http://127.0.0.1:8080/api/state/revision" in hc_script

    response_mode = {"status": 200, "body": {"state_revision": 42, "app_version": APP_VERSION}}

    class _HealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/api/state/revision":
                self.send_response(404)
                self.end_headers()
                return
            payload = json.dumps(response_mode["body"]).encode("utf-8")
            self.send_response(int(response_mode["status"]))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    port = int(httpd.server_address[1])
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    live_script = hc_script.replace("127.0.0.1:8080", f"127.0.0.1:{port}")
    try:
        ok_res = subprocess.run([sys.executable, "-c", live_script], capture_output=True, text=True, check=False)
        assert ok_res.returncode == 0, f"HEALTHCHECK failed on HTTP 200: {ok_res.stderr}"

        response_mode["status"] = 401
        response_mode["body"] = {"error_code": "passcode_required"}
        unauth_res = subprocess.run([sys.executable, "-c", live_script], capture_output=True, text=True, check=False)
        assert unauth_res.returncode != 0

        response_mode["status"] = 500
        response_mode["body"] = {"detail": "internal error"}
        err_res = subprocess.run([sys.executable, "-c", live_script], capture_output=True, text=True, check=False)
        assert err_res.returncode != 0
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)

    closed_res = subprocess.run([sys.executable, "-c", live_script], capture_output=True, text=True, check=False)
    assert closed_res.returncode != 0

    ignore_entries = {
        ln.strip()
        for ln in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }
    assert {".git", ".github", ".venv", "tests", "dist", "build", "*.db", "*.db-*"}.issubset(
        ignore_entries
    )


# ---------------------------------------------------------------------------
# 3. Zero Desktop-Bundler Runtime Coupling & Container Test Routing
# ---------------------------------------------------------------------------


def test_zero_desktop_bundler_runtime_coupling() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    all_declared = list(pyproject["project"]["dependencies"])
    for opt_group in pyproject["project"].get("optional-dependencies", {}).values():
        all_declared.extend(opt_group)
    lock_txt = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8").lower()
    for pkg_tok in ("pyinstaller", "dmgbuild", "ds-store", "ds_store", "mac-alias", "mac_alias"):
        assert not any(pkg_tok in req.lower() for req in all_declared), f"pyproject.toml leaked {pkg_tok}"
        assert pkg_tok not in lock_txt, f"requirements.lock leaked {pkg_tok}"

    for folder in ("ebenezer", "scripts", "tests"):
        for py_path in sorted((REPO_ROOT / folder).rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_mod = alias.name.split(".", 1)[0].lower()
                        assert top_mod not in {"dmgbuild", "ds_store", "mac_alias"}, (
                            f"{py_path} must not import {alias.name}"
                        )
                        if folder == "ebenezer":
                            assert not top_mod.startswith("pyinstaller"), f"{py_path} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top_mod = node.module.split(".", 1)[0].lower()
                    assert top_mod not in {"dmgbuild", "ds_store", "mac_alias"}, (
                        f"{py_path} must not import from {node.module}"
                    )
                    if folder == "ebenezer":
                        assert not top_mod.startswith("pyinstaller"), f"{py_path} imports {node.module}"


def test_container_files_route_to_packaging_suite() -> None:
    for container_trigger in (
        "Dockerfile",
        "docker-compose.yml",
        "server.json",
        "glama.json",
        ".github/workflows/docker-publish.yml",
    ):
        sel = select_affected_tests(REPO_ROOT, files=[container_trigger], gui=False)
        assert "tests/test_desktop_packaging_and_container_release.py" in sel.selected_tests, (
            f"Expected run_affected_tests.py to route {container_trigger} -> tests/test_desktop_packaging_and_container_release.py"
        )


def test_cli_print_passcode_initializes_secrets_without_acquiring_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "print_passcode_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EBENEZER_DATA_DIR", str(data_dir))
    monkeypatch.delenv("EBENEZER_DB_PATH", raising=False)

    secrets_path = data_dir / "secrets.json"
    runtime_meta_path = data_dir / desktop.RUNTIME_INSTANCE_FILENAME
    assert not secrets_path.exists()
    assert not runtime_meta_path.exists()

    active_lock = desktop.SingleInstanceLock(data_dir)
    assert active_lock.try_acquire() is True
    try:
        rc = desktop.main(["--print-passcode"])
        assert rc == 0
        captured = capsys.readouterr()
        printed_passcode = captured.out.rstrip("\r\n")
        assert captured.out == f"{printed_passcode}\n"
        assert captured.err == ""
        assert secrets_path.is_file()
        if sys.platform != "win32":
            assert (secrets_path.lstat().st_mode & 0o777) == 0o600
        assert not runtime_meta_path.exists()

        expected_passcode, _, _ = get_network_access_credentials_record(data_dir=data_dir)
        assert printed_passcode == expected_passcode

        sub_env = {
            **os.environ,
            "EBENEZER_DATA_DIR": str(data_dir),
            "EBENEZER_OFFLINE_MARKET_DATA": "1",
        }
        sub_env.pop("EBENEZER_DB_PATH", None)
        proc = subprocess.run(
            [sys.executable, "-m", "ebenezer", "--print-passcode"],
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        assert proc.returncode == 0, f"--print-passcode failed while lock held: {proc.stderr}"
        assert proc.stdout == f"{expected_passcode}\n"
        assert proc.stderr == ""
        assert not runtime_meta_path.exists()
    finally:
        active_lock.release()


def test_ghcr_docker_publish_workflow_multi_arch_contract() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "docker-publish.yml"
    assert wf_path.is_file()
    parsed = _parse_simple_yaml(wf_path.read_text(encoding="utf-8"))

    assert parsed["env"]["REGISTRY_IMAGE"] == "ghcr.io/ebenezermoneyllc/ebenezer"
    triggers = parsed["on"]
    assert "workflow_dispatch" in triggers
    push_cfg = triggers["push"]
    assert push_cfg["branches"] == ["main"]
    assert push_cfg["tags"] == ["v[0-9]+.[0-9]+.[0-9]+"]
    assert {
        "ebenezer/**",
        "Dockerfile",
        ".dockerignore",
        "docker-compose.yml",
        "server.json",
        "docs/**",
        "pyproject.toml",
        "requirements.lock",
        "LICENSE",
        ".github/workflows/docker-publish.yml",
    }.issubset(set(push_cfg["paths"]))

    jobs = parsed["jobs"]
    verify_job = jobs["verify"]
    assert verify_job["runs-on"] == "ubuntu-latest"
    assert verify_job["permissions"] == {"contents": "read"}
    verify_runs = "\n".join(str(step.get("run") or "") for step in verify_job["steps"])
    assert "--print-passcode" in verify_runs
    assert "/api/auth/unlock" in verify_runs
    assert "/api/dashboard" in verify_runs
    assert "--mcp --mcp-redact-details" in verify_runs
    assert "tools/list" in verify_runs

    build_job = jobs["build-native"]
    assert build_job["needs"] == "verify"
    assert build_job["permissions"] == {"contents": "read", "packages": "write"}
    matrix_items = build_job["strategy"]["matrix"]["include"]
    assert isinstance(matrix_items, list) and len(matrix_items) == 2
    by_platform = {item["platform"]: item for item in matrix_items}
    assert set(by_platform.keys()) == {"linux/amd64", "linux/arm64"}
    assert by_platform["linux/amd64"]["runner"] == "ubuntu-latest"
    assert by_platform["linux/arm64"]["runner"] == "ubuntu-24.04-arm"
    build_steps_by_uses = {str(step.get("uses") or ""): step for step in build_job["steps"]}
    bp_step = build_steps_by_uses["docker/build-push-action@v6"]
    assert "push-by-digest=true" in str(bp_step["with"]["outputs"])

    merge_job = jobs["merge-manifest"]
    assert merge_job["needs"] == "build-native"
    assert merge_job["permissions"] == {"contents": "read", "packages": "write"}
    merge_runs = "\n".join(str(step.get("run") or "") for step in merge_job["steps"])
    assert "docker buildx imagetools create" in merge_runs
    assert "index:io.modelcontextprotocol.server.name=io.github.ebenezermoneyllc/ebenezer" in merge_runs
    assert "docker buildx imagetools inspect" in merge_runs
    assert "linux/amd64" in merge_runs and "linux/arm64" in merge_runs

    mcp_job = jobs["publish-mcp-registry"]
    assert mcp_job["if"] == "startsWith(github.ref, 'refs/tags/v')"
    assert mcp_job["needs"] == "merge-manifest"
    assert mcp_job["permissions"] == {"id-token": "write", "contents": "read"}
    mcp_runs = "\n".join(str(step.get("run") or "") for step in mcp_job["steps"])
    assert "mcp-publisher" in mcp_runs
    assert "github-oidc" in mcp_runs
    assert "publish server.json" in mcp_runs


def test_server_json_mcp_registry_metadata_matches_app_version() -> None:
    server_json_path = REPO_ROOT / "server.json"
    assert server_json_path.is_file()
    data = json.loads(server_json_path.read_text(encoding="utf-8"))
    assert data["$schema"] == "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
    assert data["name"] == "io.github.ebenezermoneyllc/ebenezer"
    from ebenezer.config import parse_semver

    server_ver = str(data["version"])
    assert parse_semver(server_ver)[:2] == parse_semver(APP_VERSION)[:2]
    assert parse_semver(server_ver) <= parse_semver(APP_VERSION)
    assert data["websiteUrl"] == "https://ebenezermoney.com"
    assert data["repository"] == {
        "url": "https://github.com/ebenezermoneyllc/ebenezer",
        "source": "github",
    }
    assert isinstance(data["title"], str) and 10 <= len(data["title"]) <= 100
    assert isinstance(data["description"], str) and 10 <= len(data["description"]) <= 100
    assert "FIRE" in data["title"] and "Roth conversion" in data["description"]
    pkgs = data["packages"]
    assert isinstance(pkgs, list) and len(pkgs) == 1
    oci_pkg = pkgs[0]
    assert oci_pkg["registryType"] == "oci"
    assert oci_pkg["identifier"] == f"ghcr.io/ebenezermoneyllc/ebenezer:{server_ver}"
    assert oci_pkg["transport"] == {"type": "stdio"}
    pkg_arg_vals = [a.get("value") or a.get("name") for a in oci_pkg["packageArguments"]]
    assert "--mcp" in pkg_arg_vals
    assert "--mcp-redact-details" in pkg_arg_vals

    glama_json_path = REPO_ROOT / "glama.json"
    assert glama_json_path.is_file()
    glama_data = json.loads(glama_json_path.read_text(encoding="utf-8"))
    assert glama_data["$schema"] == "https://glama.ai/mcp/schemas/server.json"
    maintainers = glama_data.get("maintainers")
    assert isinstance(maintainers, list) and len(maintainers) >= 1
    assert all(isinstance(m, str) and m.strip() for m in maintainers)
    assert len(set(maintainers)) == len(maintainers)
