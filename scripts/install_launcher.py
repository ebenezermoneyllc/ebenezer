#!/usr/bin/env python3
"""
Cross-Platform Local Desktop Launcher Installer (`scripts/install_launcher.py`).

100% stdlib script that optionally bootstraps `.venv` + `requirements.lock` (`--setup`)
and installs a locally generated native OS launcher that always runs your live Ebenezer
Money source tree with zero Gatekeeper or SmartScreen warnings:
  - macOS:   `/Applications/Ebenezer Money.app` (falls back to `~/Applications` if non-admin; + optional Desktop alias & LaunchAgent)
  - Windows: Start Menu `.lnk` invoking `.venv\\Scripts\\pythonw.exe` (+ optional Desktop & Startup `.lnk`)
  - Linux:   `~/.local/share/applications/ebenezer-money.desktop` (+ optional Desktop & autostart `.desktop`)

Examples:
  # One-command first-time setup + local app icon (prompts for Desktop & start-at-login):
  python3 scripts/install_launcher.py --setup

  # Install or refresh the local app icon using an existing .venv:
  .venv/bin/python scripts/install_launcher.py --desktop --start-at-login

  # Remove only the start-at-login entry, or remove all launcher files (keeps SQLite data):
  .venv/bin/python scripts/install_launcher.py --remove-start-at-login
  .venv/bin/python scripts/install_launcher.py --uninstall
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import os
from pathlib import Path
import plistlib
import shlex
import shutil
import stat
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
MIN_PYTHON_VERSION: Tuple[int, int] = (3, 12)
APP_DISPLAY_NAME: str = "Ebenezer Money"
APP_COMMENT: str = (
    "Local-first personal finance register, portfolio backtester, and retirement tax simulator"
)
MACOS_BUNDLE_ID: str = "com.ebenezermoney.local-launcher"
MACOS_LAUNCHAGENT_LABEL: str = "com.ebenezermoney.server"
MACOS_APP_FILENAME: str = "Ebenezer Money.app"
MACOS_PLIST_FILENAME: str = f"{MACOS_LAUNCHAGENT_LABEL}.plist"
WINDOWS_SHORTCUT_FILENAME: str = "Ebenezer Money.lnk"
LINUX_DESKTOP_FILENAME: str = "ebenezer-money.desktop"
DEFAULT_PORT: int = 8080

SUPPORTED_PLATFORMS: Tuple[str, ...] = ("darwin", "win32", "linux")
REQUIRED_VERIFY_IMPORTS: Tuple[str, ...] = (
    "ebenezer",
    "fastapi",
    "uvicorn",
    "numpy",
    "pandas",
    "pydantic",
    "httpx",
    "curl_cffi",
    "jinja2",
)


@dataclass(frozen=True)
class LauncherInstallResult:
    """Structured summary returned by `install_launcher()` / `uninstall_launcher()`."""

    platform_key: str
    action: str
    dry_run: bool
    venv_python: Optional[Path] = None
    primary_path: Optional[Path] = None
    desktop_path: Optional[Path] = None
    autostart_path: Optional[Path] = None
    removed_paths: Tuple[Path, ...] = field(default_factory=tuple)
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    notes: Tuple[str, ...] = field(default_factory=tuple)


def normalize_platform_key(raw_platform: Optional[str] = None) -> str:
    """Normalizes `sys.platform` or an explicit platform override into `darwin | win32 | linux`."""
    raw = str(raw_platform if raw_platform is not None else sys.platform).strip().lower()
    if raw in ("darwin", "macos", "osx", "mac"):
        return "darwin"
    if raw in ("win32", "windows", "win"):
        return "win32"
    if raw.startswith("linux"):
        return "linux"
    raise ValueError(
        f"Unsupported platform {raw_platform!r}; expected one of {SUPPORTED_PLATFORMS}."
    )


def check_minimum_python(
    version_info: Sequence[int] = sys.version_info,
    *,
    platform_key: Optional[str] = None,
) -> Tuple[bool, str]:
    """Verifies the active interpreter meets Python >= 3.12 and returns actionable guidance if not."""
    major = int(version_info[0]) if len(version_info) > 0 else 0
    minor = int(version_info[1]) if len(version_info) > 1 else 0
    micro = int(version_info[2]) if len(version_info) > 2 else 0
    found = f"{major}.{minor}.{micro}"
    if (major, minor) >= MIN_PYTHON_VERSION:
        return True, f"Python {found}"

    plat = normalize_platform_key(platform_key) if platform_key else (
        normalize_platform_key(sys.platform)
        if sys.platform.startswith(("darwin", "win32", "linux"))
        else "linux"
    )
    extra = ""
    if plat == "darwin":
        extra = (
            " macOS's built-in /usr/bin/python3 is Python 3.9 and cannot install Ebenezer Money's "
            "pinned dependencies. Install Python 3.12 or 3.13 from https://www.python.org/downloads/macos/ "
            "(or via Homebrew: `brew install python@3.13`), then re-run this script with that python3."
        )
    elif plat == "win32":
        extra = (
            " Install Python 3.12 or 3.13 (64-bit) from https://www.python.org/downloads/windows/ "
            "(check 'Add python.exe to PATH'), then re-run `py -3 scripts\\install_launcher.py --setup`."
        )
    else:
        extra = (
            " Install Python 3.12+ (plus `python3-venv` on Debian/Ubuntu) and re-run with that interpreter."
        )
    return (
        False,
        f"Ebenezer Money requires Python {MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}+, "
        f"but this command ran under Python {found}.{extra}",
    )


def read_canonical_app_version(repo_root: Path = REPO_ROOT) -> str:
    """Reads `__version__` from `ebenezer/__init__.py` via AST without importing third-party deps."""
    init_path = Path(repo_root) / "ebenezer" / "__init__.py"
    if not init_path.is_file():
        raise FileNotFoundError(f"Could not find Ebenezer Money package at {init_path}.")
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "__version__"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    ver = node.value.value.strip()
                    if ver:
                        return ver
    raise RuntimeError(f"Could not read canonical __version__ from {init_path}.")


def default_data_dir_for_platform(platform_key: str, *, home_dir: Optional[Path] = None) -> Path:
    """Resolves Ebenezer Money's default OS data directory without importing third-party deps."""
    env_override = os.environ.get("EBENEZER_DATA_DIR", "").strip()
    if env_override:
        return Path(os.path.expanduser(env_override))
    home = Path(home_dir) if home_dir is not None else Path.home()
    if platform_key == "darwin":
        return home / "Library" / "Application Support" / APP_DISPLAY_NAME
    if platform_key == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return Path(local_app) / APP_DISPLAY_NAME
        return home / "AppData" / "Local" / APP_DISPLAY_NAME
    return home / ".ebenezer"


def _abspath_preserving_symlink(path: Path) -> Path:
    """Normalizes `path` to an absolute path WITHOUT dereferencing `.venv/bin/python` symlinks."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def resolve_venv_python(
    repo_root: Path,
    platform_key: str,
    *,
    windowless: bool = False,
    explicit_venv_python: Optional[Path] = None,
) -> Path:
    """Resolves the `.venv` Python binary inside `repo_root` (preserving `.venv` symlinks)."""
    if explicit_venv_python is not None:
        return _abspath_preserving_symlink(explicit_venv_python)
    venv_dir = Path(repo_root).resolve() / ".venv"
    if platform_key == "win32":
        if windowless:
            pyw = venv_dir / "Scripts" / "pythonw.exe"
            if pyw.is_file():
                return pyw
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def resolve_default_install_dirs(
    platform_key: str,
    *,
    home_dir: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    system_applications_dir: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    """Returns `(app_dir, desktop_dir, autostart_dir)` for the target platform."""
    home = Path(home_dir) if home_dir is not None else Path.home()
    env_map = os.environ if env is None else env
    if platform_key == "darwin":
        sys_apps = (
            Path(system_applications_dir)
            if system_applications_dir is not None
            else (None if home_dir is not None else Path("/Applications"))
        )
        if sys_apps is not None and sys_apps.is_dir() and os.access(sys_apps, os.W_OK):
            app_dir = sys_apps
        else:
            app_dir = home / "Applications"
        return (
            app_dir,
            home / "Desktop",
            home / "Library" / "LaunchAgents",
        )
    if platform_key == "win32":
        appdata_raw = str(env_map.get("APPDATA") or "").strip()
        appdata = Path(appdata_raw) if appdata_raw else (home / "AppData" / "Roaming")
        programs = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        desktop = home / "Desktop"
        startup = programs / "Startup"
        return (programs, desktop, startup)
    xdg_data_raw = str(env_map.get("XDG_DATA_HOME") or "").strip()
    xdg_data = Path(xdg_data_raw) if xdg_data_raw else (home / ".local" / "share")
    xdg_cfg_raw = str(env_map.get("XDG_CONFIG_HOME") or "").strip()
    xdg_cfg = Path(xdg_cfg_raw) if xdg_cfg_raw else (home / ".config")
    return (
        xdg_data / "applications",
        home / "Desktop",
        xdg_cfg / "autostart",
    )


def collect_path_warnings(
    repo_root: Path,
    platform_key: str,
    *,
    home_dir: Optional[Path] = None,
    system_applications_dir: Optional[Path] = None,
    start_at_login: bool = False,
) -> List[str]:
    """Detects common OS folder pitfalls (macOS TCC folders, legacy DMG install, Windows OneDrive)."""
    warnings: List[str] = []
    resolved_repo = Path(repo_root).resolve()
    home = (Path(home_dir) if home_dir is not None else Path.home()).resolve()

    if platform_key == "darwin":
        for tcc_name in ("Downloads", "Documents", "Desktop"):
            tcc_dir = (home / tcc_name).resolve()
            if resolved_repo == tcc_dir or resolved_repo.is_relative_to(tcc_dir):
                extra = (
                    " macOS can block background Login Items or LaunchAgents from reading files inside "
                    f"~/{tcc_name}."
                    if start_at_login
                    else " macOS may show extra folder-permission prompts (or block Login Items)."
                )
                warnings.append(
                    f"Your Ebenezer Money folder is inside ~/{tcc_name} ({resolved_repo}).{extra} "
                    "For trouble-free launches, consider moving the folder to ~/EbenezerMoney (or ~/Apps/EbenezerMoney) "
                    "and re-running scripts/install_launcher.py."
                )
                break
        sys_apps = (
            Path(system_applications_dir)
            if system_applications_dir is not None
            else Path("/Applications")
        )
        legacy_dmg_app = sys_apps / MACOS_APP_FILENAME
        if legacy_dmg_app.exists() and not _is_owned_macos_local_launcher(legacy_dmg_app):
            warnings.append(
                f"Detected an existing copy at {legacy_dmg_app}. If that is an older frozen .dmg install, "
                "remove it from /Applications and System Settings -> General -> Login Items so it does not "
                "compete with your live-source launcher."
            )

    if platform_key == "win32":
        if any("onedrive" in part.lower() for part in resolved_repo.parts):
            warnings.append(
                f"Your Ebenezer Money folder is inside a OneDrive-synced path ({resolved_repo}). "
                "OneDrive can lock .venv DLL/PYD files during installs or launches. Consider moving the "
                "folder to a local path such as C:\\Apps\\EbenezerMoney and re-running scripts\\install_launcher.py."
            )

    return warnings


def bootstrap_venv(
    repo_root: Path,
    platform_key: str,
    *,
    dry_run: bool = False,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Path:
    """Creates `.venv`, installs pinned `requirements.lock` (`--no-deps`), and verifies core imports."""
    ok, msg = check_minimum_python(sys.version_info, platform_key=platform_key)
    if not ok:
        raise RuntimeError(msg)

    resolved_repo = Path(repo_root).resolve()
    lock_file = resolved_repo / "requirements.lock"
    if not lock_file.is_file():
        raise FileNotFoundError(f"Missing requirements.lock in {resolved_repo}.")

    venv_dir = resolved_repo / ".venv"
    venv_cli_py = resolve_venv_python(resolved_repo, platform_key, windowless=False)
    exec_fn = runner if runner is not None else subprocess.run

    if dry_run:
        return venv_cli_py

    if not venv_cli_py.is_file():
        print(f"[setup] Creating isolated virtual environment at {venv_dir}...", flush=True)
        proc = exec_fn(
            [sys.executable, "-m", "venv", str(venv_dir)],
            cwd=str(resolved_repo),
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            linux_hint = (
                " On Debian/Ubuntu, install `sudo apt install python3-venv` and re-run."
                if platform_key == "linux"
                else ""
            )
            raise RuntimeError(
                f"Failed to create virtual environment at {venv_dir} (exit {proc.returncode}).{linux_hint}"
            )

    print(f"[setup] Installing pinned packages from {lock_file.name}...", flush=True)
    pip_proc = exec_fn(
        [str(venv_cli_py), "-m", "pip", "install", "--no-deps", "-r", str(lock_file)],
        cwd=str(resolved_repo),
        text=True,
        check=False,
    )
    if pip_proc.returncode != 0:
        raise RuntimeError(
            f"pip install --no-deps -r requirements.lock failed (exit {pip_proc.returncode}). "
            "Check your Python version (3.12+ required) and network/proxy settings."
        )

    verify_code = f"import {', '.join(REQUIRED_VERIFY_IMPORTS)}"
    print("[setup] Verifying Ebenezer Money imports...", flush=True)
    verify_proc = exec_fn(
        [str(venv_cli_py), "-c", verify_code],
        cwd=str(resolved_repo),
        text=True,
        check=False,
    )
    if verify_proc.returncode != 0:
        raise RuntimeError(
            f"Import verification failed inside {venv_dir} (exit {verify_proc.returncode})."
        )
    return venv_cli_py


def _build_launch_args(*, port: Optional[int] = None, no_browser: bool = False) -> List[str]:
    args: List[str] = ["-m", "ebenezer"]
    if port is not None and int(port) != DEFAULT_PORT:
        args.extend(["--port", str(int(port))])
    if no_browser:
        args.append("--no-browser")
    return args


def render_macos_launcher_script(
    repo_root: Path,
    venv_python: Path,
    *,
    port: Optional[int] = None,
) -> str:
    """Renders the POSIX `/bin/sh` wrapper placed at `Contents/MacOS/Ebenezer Money`."""
    q_repo = shlex.quote(str(Path(repo_root).resolve()))
    q_py = shlex.quote(str(_abspath_preserving_symlink(venv_python)))
    launch_args = " ".join(shlex.quote(a) for a in _build_launch_args(port=port, no_browser=False))
    return (
        "#!/bin/sh\n"
        "# Locally generated Ebenezer Money thin launcher (runs your live source & .venv directly).\n"
        f"REPO_DIR={q_repo}\n"
        f"VENV_PY={q_py}\n"
        'DATA_DIR="${EBENEZER_DATA_DIR:-$HOME/Library/Application Support/Ebenezer Money}"\n'
        'LOG_DIR="$DATA_DIR/logs"\n'
        'ERR_LOG="$LOG_DIR/launcher-stderr.log"\n'
        "\n"
        "show_alert() {\n"
        '  /usr/bin/osascript -e \'on run argv\' '
        '-e \'display alert "Ebenezer Money" message (item 1 of argv) as critical\' '
        '-e \'end run\' -- "$1" >/dev/null 2>&1 || true\n'
        "}\n"
        "\n"
        'if [ ! -d "$REPO_DIR" ]; then\n'
        '  show_alert "Ebenezer Money source folder was not found at:\n$REPO_DIR\n\nIf you moved the folder, re-run scripts/install_launcher.py from the new location."\n'
        "  exit 1\n"
        "fi\n"
        "\n"
        'if [ ! -x "$VENV_PY" ]; then\n'
        '  show_alert "Ebenezer Money virtual environment (.venv) was not found at:\n$VENV_PY\n\nRe-run: python3 scripts/install_launcher.py --setup"\n'
        "  exit 1\n"
        "fi\n"
        "\n"
        'mkdir -p "$DATA_DIR" "$LOG_DIR" 2>/dev/null || true\n'
        'chmod 700 "$DATA_DIR" "$LOG_DIR" 2>/dev/null || true\n'
        ': > "$ERR_LOG" 2>/dev/null || true\n'
        'chmod 600 "$ERR_LOG" 2>/dev/null || true\n'
        'printf \'%s INFO [ebenezer.launcher] Starting Ebenezer Money via macOS launcher\\n\' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$ERR_LOG" 2>/dev/null || true\n'
        'START_LINES="$(wc -l < "$ERR_LOG" 2>/dev/null | tr -d \' \' || echo 0)"\n'
        'case "${1:-}" in\n'
        "  -psn_*) shift ;;\n"
        "esac\n"
        "\n"
        'cd "$REPO_DIR" || exit 1\n'
        f'"$VENV_PY" {launch_args} "$@" 2>>"$ERR_LOG"\n'
        "RC=$?\n"
        'if [ "$RC" -ne 0 ]; then\n'
        '  TAIL_MSG="$(tail -n +"$((START_LINES + 1))" "$ERR_LOG" 2>/dev/null | tail -n 12 || true)"\n'
        '  show_alert "Ebenezer Money exited unexpectedly (code $RC).\n\n$TAIL_MSG\n\nFull details: $ERR_LOG"\n'
        "fi\n"
        'exit "$RC"\n'
    )


def build_macos_info_plist_dict(version: str) -> Dict[str, object]:
    """Builds the `Contents/Info.plist` dictionary for the local macOS thin `.app` launcher."""
    return {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": APP_DISPLAY_NAME,
        "CFBundleExecutable": APP_DISPLAY_NAME,
        "CFBundleIconFile": "ebenezer.icns",
        "CFBundleIdentifier": MACOS_BUNDLE_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": APP_DISPLAY_NAME,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": str(version),
        "CFBundleVersion": str(version),
        "LSApplicationCategoryType": "public.app-category.finance",
        "LSMinimumSystemVersion": "12.0",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSHumanReadableCopyright": "Copyright © 2026 Ebenezer Money LLC. All Rights Reserved.",
    }


def build_macos_launchagent_plist_dict(
    repo_root: Path,
    venv_python: Path,
    *,
    port: Optional[int] = None,
    log_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Builds the per-user macOS LaunchAgent plist (`RunAtLoad=True`, `KeepAlive=False`)."""
    resolved_repo = Path(repo_root).resolve()
    preserved_py = _abspath_preserving_symlink(venv_python)
    program_args = [str(preserved_py), *_build_launch_args(port=port, no_browser=True)]
    target_log = (
        Path(log_path)
        if log_path is not None
        else (default_data_dir_for_platform("darwin") / "logs" / "launchagent.log")
    )
    return {
        "Label": MACOS_LAUNCHAGENT_LABEL,
        "ProgramArguments": program_args,
        "WorkingDirectory": str(resolved_repo),
        "RunAtLoad": True,
        "KeepAlive": False,
        "StandardOutPath": str(target_log),
        "StandardErrorPath": str(target_log),
    }


def _ps_single_quote(value: str) -> str:
    """Safely wraps a string in PowerShell single quotes (doubling embedded single quotes)."""
    return "'" + str(value).replace("'", "''") + "'"


def build_windows_shortcut_powershell(
    shortcut_path: Path,
    target_python: Path,
    repo_root: Path,
    icon_path: Path,
    *,
    port: Optional[int] = None,
    no_browser: bool = False,
) -> str:
    """Builds an injection-safe PowerShell snippet creating a local Windows `.lnk` shortcut."""
    args_str = " ".join(_build_launch_args(port=port, no_browser=no_browser))
    lines = [
        "$ErrorActionPreference = 'Stop'",
        "$WshShell = New-Object -ComObject WScript.Shell",
        f"$Shortcut = $WshShell.CreateShortcut({_ps_single_quote(str(shortcut_path))})",
        f"$Shortcut.TargetPath = {_ps_single_quote(str(_abspath_preserving_symlink(target_python)))}",
        f"$Shortcut.Arguments = {_ps_single_quote(args_str)}",
        f"$Shortcut.WorkingDirectory = {_ps_single_quote(str(Path(repo_root).resolve()))}",
        f"$Shortcut.IconLocation = {_ps_single_quote(str(Path(icon_path).resolve()) + ',0')}",
        f"$Shortcut.Description = {_ps_single_quote(APP_COMMENT)}",
        "$Shortcut.WindowStyle = 7",
        "$Shortcut.Save()",
    ]
    return "; ".join(lines)


def _quote_freedesktop_exec_arg(arg: str) -> str:
    """Quotes an argument for FreeDesktop `.desktop` `Exec=` per Desktop Entry Specification."""
    s = str(arg)
    if not s:
        return '""'
    needs_quote = any(ch.isspace() or ch in "\"'`\\$><~|&;()*?#=" for ch in s)
    if not needs_quote:
        return s
    escaped = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("`", "\\`")
        .replace("%", "%%")
    )
    return f'"{escaped}"'


def render_linux_desktop_entry(
    repo_root: Path,
    venv_python: Path,
    icon_path: Path,
    *,
    port: Optional[int] = None,
    no_browser: bool = False,
) -> str:
    """Renders a FreeDesktop `.desktop` launcher entry pointing at the live local `.venv`."""
    cmd_parts = [str(_abspath_preserving_symlink(venv_python)), *_build_launch_args(port=port, no_browser=no_browser)]
    exec_line = " ".join(_quote_freedesktop_exec_arg(p) for p in cmd_parts)
    name = f"{APP_DISPLAY_NAME} (Background Server)" if no_browser else APP_DISPLAY_NAME
    return "\n".join(
        [
            "[Desktop Entry]",
            "Version=1.0",
            "Type=Application",
            f"Name={name}",
            f"Comment={APP_COMMENT}",
            f"Exec={exec_line}",
            f"Path={Path(repo_root).resolve()}",
            f"Icon={Path(icon_path).resolve()}",
            "Terminal=false",
            "Categories=Office;Finance;",
            "StartupNotify=false",
            "X-Ebenezer-Launcher=local-source",
            "",
        ]
    )


def _is_owned_macos_local_launcher(app_bundle: Path) -> bool:
    """Verifies `app_bundle` was created by `install_launcher.py` before overwriting/removing."""
    if not app_bundle.exists():
        return True
    if app_bundle.is_symlink() or not app_bundle.is_dir():
        return False
    plist_path = app_bundle / "Contents" / "Info.plist"
    if not plist_path.is_file():
        return False
    try:
        data = plistlib.loads(plist_path.read_bytes())
    except Exception:
        return False
    return isinstance(data, dict) and data.get("CFBundleIdentifier") == MACOS_BUNDLE_ID


def _run_macos_launchctl(
    action: str,
    plist_path: Path,
    *,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Optional[str]:
    """Loads or unloads `com.ebenezermoney.server` via `launchctl` on live macOS sessions."""
    if sys.platform != "darwin" or not hasattr(os, "getuid"):
        return None
    uid = os.getuid()
    domain = f"gui/{uid}"
    exec_fn = runner if runner is not None else subprocess.run
    if action == "unload":
        exec_fn(
            ["launchctl", "bootout", f"{domain}/{MACOS_LAUNCHAGENT_LABEL}"],
            capture_output=True,
            text=True,
            check=False,
        )
        return None
    if action == "load":
        exec_fn(
            ["launchctl", "bootout", f"{domain}/{MACOS_LAUNCHAGENT_LABEL}"],
            capture_output=True,
            text=True,
            check=False,
        )
        proc = exec_fn(
            ["launchctl", "bootstrap", domain, str(plist_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return (
                f"LaunchAgent plist was written to {plist_path}, but `launchctl bootstrap` "
                f"returned exit {proc.returncode}; it will load automatically on your next login."
            )
    return None


def _install_macos(
    *,
    repo_root: Path,
    venv_python: Path,
    version: str,
    app_dir: Path,
    desktop_dir: Path,
    autostart_dir: Path,
    include_desktop: bool,
    start_at_login: bool,
    port: Optional[int],
    dry_run: bool,
    run_system_hooks: bool,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Tuple[Path, Optional[Path], Optional[Path], List[str]]:
    notes: List[str] = []
    icon_src = repo_root / "ebenezer" / "static" / "brand" / "ebenezer.icns"
    if not icon_src.is_file():
        raise FileNotFoundError(f"Missing macOS brand icon: {icon_src}")

    app_bundle = app_dir / MACOS_APP_FILENAME
    if app_bundle.exists() and not _is_owned_macos_local_launcher(app_bundle):
        raise RuntimeError(
            f"Refusing to overwrite existing {app_bundle} because its CFBundleIdentifier is not "
            f"{MACOS_BUNDLE_ID!r}. Remove or rename it first."
        )

    desktop_link: Optional[Path] = (desktop_dir / MACOS_APP_FILENAME) if include_desktop else None
    plist_path: Optional[Path] = (autostart_dir / MACOS_PLIST_FILENAME) if start_at_login else None

    if not dry_run:
        contents_dir = app_bundle / "Contents"
        macos_dir = contents_dir / "MacOS"
        res_dir = contents_dir / "Resources"
        macos_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)

        info_bytes = plistlib.dumps(build_macos_info_plist_dict(version), fmt=plistlib.FMT_XML)
        (contents_dir / "Info.plist").write_bytes(info_bytes)
        shutil.copy2(icon_src, res_dir / "ebenezer.icns")

        exe_path = macos_dir / APP_DISPLAY_NAME
        exe_path.write_text(
            render_macos_launcher_script(repo_root, venv_python, port=port),
            encoding="utf-8",
            newline="\n",
        )
        os.chmod(exe_path, 0o755)

        if desktop_link is not None:
            desktop_dir.mkdir(parents=True, exist_ok=True)
            if desktop_link.is_symlink():
                desktop_link.unlink()
            elif desktop_link.exists():
                raise RuntimeError(
                    f"Refusing to overwrite existing non-symlink file/folder at {desktop_link}."
                )
            desktop_link.symlink_to(app_bundle)

        if plist_path is not None:
            autostart_dir.mkdir(parents=True, exist_ok=True)
            log_dir = default_data_dir_for_platform("darwin") / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with_mode = stat.S_IRWXU
            try:
                os.chmod(log_dir, with_mode)
            except OSError:
                pass
            agent_bytes = plistlib.dumps(
                build_macos_launchagent_plist_dict(
                    repo_root,
                    venv_python,
                    port=port,
                    log_path=log_dir / "launchagent.log",
                ),
                fmt=plistlib.FMT_XML,
            )
            plist_path.write_bytes(agent_bytes)
            if run_system_hooks:
                note = _run_macos_launchctl("load", plist_path, runner=runner)
                if note:
                    notes.append(note)

    notes.append(
        f"Tip: You can also drag {app_bundle} into your Dock or "
        "System Settings -> General -> Login Items."
    )
    return app_bundle, desktop_link, plist_path, notes


def _run_windows_powershell_shortcut(
    ps_script: str,
    *,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> None:
    exec_fn = runner if runner is not None else subprocess.run
    exe = shutil.which("powershell.exe") or shutil.which("pwsh") or "powershell.exe"
    proc = exec_fn(
        [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"PowerShell shortcut creation failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )


def _install_windows(
    *,
    repo_root: Path,
    venv_python: Path,
    app_dir: Path,
    desktop_dir: Path,
    autostart_dir: Path,
    include_desktop: bool,
    start_at_login: bool,
    port: Optional[int],
    dry_run: bool,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Tuple[Path, Optional[Path], Optional[Path], List[str]]:
    notes: List[str] = []
    icon_src = repo_root / "ebenezer" / "static" / "brand" / "ebenezer.ico"
    if not icon_src.is_file():
        raise FileNotFoundError(f"Missing Windows brand icon: {icon_src}")

    primary_lnk = app_dir / WINDOWS_SHORTCUT_FILENAME
    desktop_lnk: Optional[Path] = (desktop_dir / WINDOWS_SHORTCUT_FILENAME) if include_desktop else None
    startup_lnk: Optional[Path] = (
        (autostart_dir / WINDOWS_SHORTCUT_FILENAME) if start_at_login else None
    )

    if not dry_run:
        app_dir.mkdir(parents=True, exist_ok=True)
        _run_windows_powershell_shortcut(
            build_windows_shortcut_powershell(
                primary_lnk, venv_python, repo_root, icon_src, port=port, no_browser=False
            ),
            runner=runner,
        )
        if desktop_lnk is not None:
            desktop_dir.mkdir(parents=True, exist_ok=True)
            _run_windows_powershell_shortcut(
                build_windows_shortcut_powershell(
                    desktop_lnk, venv_python, repo_root, icon_src, port=port, no_browser=False
                ),
                runner=runner,
            )
        if startup_lnk is not None:
            autostart_dir.mkdir(parents=True, exist_ok=True)
            _run_windows_powershell_shortcut(
                build_windows_shortcut_powershell(
                    startup_lnk, venv_python, repo_root, icon_src, port=port, no_browser=True
                ),
                runner=runner,
            )

    notes.append(
        "Tip: Right-click Ebenezer Money in the Start Menu to pin it to your Taskbar."
    )
    return primary_lnk, desktop_lnk, startup_lnk, notes


def _install_linux(
    *,
    repo_root: Path,
    venv_python: Path,
    app_dir: Path,
    desktop_dir: Path,
    autostart_dir: Path,
    include_desktop: bool,
    start_at_login: bool,
    port: Optional[int],
    dry_run: bool,
    run_system_hooks: bool,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> Tuple[Path, Optional[Path], Optional[Path], List[str]]:
    notes: List[str] = []
    icon_src = repo_root / "ebenezer" / "static" / "brand" / "icon-512.png"
    if not icon_src.is_file():
        raise FileNotFoundError(f"Missing Linux brand icon: {icon_src}")

    primary_desktop = app_dir / LINUX_DESKTOP_FILENAME
    desktop_shortcut: Optional[Path] = (
        (desktop_dir / LINUX_DESKTOP_FILENAME) if include_desktop else None
    )
    autostart_entry: Optional[Path] = (
        (autostart_dir / LINUX_DESKTOP_FILENAME) if start_at_login else None
    )

    if not dry_run:
        entry_text = render_linux_desktop_entry(
            repo_root, venv_python, icon_src, port=port, no_browser=False
        )
        app_dir.mkdir(parents=True, exist_ok=True)
        primary_desktop.write_text(entry_text, encoding="utf-8", newline="\n")
        os.chmod(primary_desktop, 0o644)

        if desktop_shortcut is not None:
            desktop_dir.mkdir(parents=True, exist_ok=True)
            desktop_shortcut.write_text(entry_text, encoding="utf-8", newline="\n")
            os.chmod(desktop_shortcut, 0o755)
            if run_system_hooks and shutil.which("gio"):
                exec_fn = runner if runner is not None else subprocess.run
                exec_fn(
                    ["gio", "set", str(desktop_shortcut), "metadata::trusted", "true"],
                    capture_output=True,
                    text=True,
                    check=False,
                )

        if autostart_entry is not None:
            autostart_dir.mkdir(parents=True, exist_ok=True)
            autostart_text = render_linux_desktop_entry(
                repo_root, venv_python, icon_src, port=port, no_browser=True
            )
            autostart_entry.write_text(autostart_text, encoding="utf-8", newline="\n")
            os.chmod(autostart_entry, 0o644)

    return primary_desktop, desktop_shortcut, autostart_entry, notes


def install_launcher(
    *,
    repo_root: Path = REPO_ROOT,
    platform_override: Optional[str] = None,
    setup_venv: bool = False,
    include_desktop: bool = False,
    start_at_login: bool = False,
    port: Optional[int] = None,
    dry_run: bool = False,
    app_dir: Optional[Path] = None,
    desktop_dir: Optional[Path] = None,
    autostart_dir: Optional[Path] = None,
    venv_python_override: Optional[Path] = None,
    home_dir: Optional[Path] = None,
    system_applications_dir: Optional[Path] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> LauncherInstallResult:
    """Installs a locally generated native OS launcher for `repo_root`."""
    platform_key = normalize_platform_key(platform_override)
    resolved_repo = Path(repo_root).resolve()
    version = read_canonical_app_version(resolved_repo)

    if setup_venv:
        bootstrap_venv(resolved_repo, platform_key, dry_run=dry_run, runner=runner)

    venv_py = resolve_venv_python(
        resolved_repo,
        platform_key,
        windowless=(platform_key == "win32"),
        explicit_venv_python=venv_python_override,
    )
    if not dry_run and not venv_py.is_file():
        raise FileNotFoundError(
            f"Virtual environment Python not found at {venv_py}. "
            "Run with `--setup` first (e.g. `python3 scripts/install_launcher.py --setup`)."
        )

    def_app, def_desktop, def_autostart = resolve_default_install_dirs(
        platform_key,
        home_dir=home_dir,
        system_applications_dir=system_applications_dir,
    )
    eff_app_dir = Path(app_dir).expanduser().resolve() if app_dir is not None else def_app
    eff_desktop_dir = (
        Path(desktop_dir).expanduser().resolve() if desktop_dir is not None else def_desktop
    )
    eff_autostart_dir = (
        Path(autostart_dir).expanduser().resolve() if autostart_dir is not None else def_autostart
    )
    is_custom_test_dir = (
        platform_override is not None
        or app_dir is not None
        or autostart_dir is not None
        or home_dir is not None
    )

    warnings = collect_path_warnings(
        resolved_repo,
        platform_key,
        home_dir=home_dir,
        system_applications_dir=system_applications_dir,
        start_at_login=start_at_login,
    )

    if platform_key == "darwin":
        primary, desktop_p, autostart_p, notes = _install_macos(
            repo_root=resolved_repo,
            venv_python=venv_py,
            version=version,
            app_dir=eff_app_dir,
            desktop_dir=eff_desktop_dir,
            autostart_dir=eff_autostart_dir,
            include_desktop=include_desktop,
            start_at_login=start_at_login,
            port=port,
            dry_run=dry_run,
            run_system_hooks=(not is_custom_test_dir),
            runner=runner,
        )
        # If installed to /Applications, remove any older local-launcher duplicate in ~/Applications
        if not dry_run and app_dir is None:
            user_apps_copy = (
                (Path(home_dir) if home_dir is not None else Path.home()) / "Applications" / MACOS_APP_FILENAME
            )
            if (
                user_apps_copy.resolve() != primary.resolve()
                and user_apps_copy.exists()
                and _is_owned_macos_local_launcher(user_apps_copy)
            ):
                shutil.rmtree(user_apps_copy)
    elif platform_key == "win32":
        primary, desktop_p, autostart_p, notes = _install_windows(
            repo_root=resolved_repo,
            venv_python=venv_py,
            app_dir=eff_app_dir,
            desktop_dir=eff_desktop_dir,
            autostart_dir=eff_autostart_dir,
            include_desktop=include_desktop,
            start_at_login=start_at_login,
            port=port,
            dry_run=dry_run,
            runner=runner,
        )
    else:
        primary, desktop_p, autostart_p, notes = _install_linux(
            repo_root=resolved_repo,
            venv_python=venv_py,
            app_dir=eff_app_dir,
            desktop_dir=eff_desktop_dir,
            autostart_dir=eff_autostart_dir,
            include_desktop=include_desktop,
            start_at_login=start_at_login,
            port=port,
            dry_run=dry_run,
            run_system_hooks=(not is_custom_test_dir),
            runner=runner,
        )

    return LauncherInstallResult(
        platform_key=platform_key,
        action="install",
        dry_run=dry_run,
        venv_python=venv_py,
        primary_path=primary,
        desktop_path=desktop_p,
        autostart_path=autostart_p,
        warnings=tuple(warnings),
        notes=tuple(notes),
    )


def uninstall_launcher(
    *,
    platform_override: Optional[str] = None,
    only_autostart: bool = False,
    dry_run: bool = False,
    app_dir: Optional[Path] = None,
    desktop_dir: Optional[Path] = None,
    autostart_dir: Optional[Path] = None,
    home_dir: Optional[Path] = None,
    system_applications_dir: Optional[Path] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> LauncherInstallResult:
    """Removes launcher/autostart files created by `install_launcher()` without touching user data."""
    platform_key = normalize_platform_key(platform_override)
    def_app, def_desktop, def_autostart = resolve_default_install_dirs(
        platform_key,
        home_dir=home_dir,
        system_applications_dir=system_applications_dir,
    )
    eff_app_dir = Path(app_dir).expanduser().resolve() if app_dir is not None else def_app
    eff_desktop_dir = (
        Path(desktop_dir).expanduser().resolve() if desktop_dir is not None else def_desktop
    )
    eff_autostart_dir = (
        Path(autostart_dir).expanduser().resolve() if autostart_dir is not None else def_autostart
    )
    is_custom_test_dir = (
        platform_override is not None
        or app_dir is not None
        or autostart_dir is not None
        or home_dir is not None
    )

    removed: List[Path] = []
    notes: List[str] = []

    if platform_key == "darwin":
        plist_path = eff_autostart_dir / MACOS_PLIST_FILENAME
        if plist_path.exists() or plist_path.is_symlink():
            if not dry_run:
                if not is_custom_test_dir:
                    _run_macos_launchctl("unload", plist_path, runner=runner)
                plist_path.unlink(missing_ok=True)
            removed.append(plist_path)
        if not only_autostart:
            desktop_link = eff_desktop_dir / MACOS_APP_FILENAME
            if desktop_link.is_symlink():
                if not dry_run:
                    desktop_link.unlink(missing_ok=True)
                removed.append(desktop_link)
            candidate_bundles: List[Path] = [eff_app_dir / MACOS_APP_FILENAME]
            if app_dir is None:
                home_ref = Path(home_dir) if home_dir is not None else Path.home()
                alt_user_app = home_ref / "Applications" / MACOS_APP_FILENAME
                if alt_user_app not in candidate_bundles:
                    candidate_bundles.append(alt_user_app)
            for app_bundle in candidate_bundles:
                if app_bundle.exists():
                    if _is_owned_macos_local_launcher(app_bundle):
                        if not dry_run:
                            shutil.rmtree(app_bundle)
                        removed.append(app_bundle)
                    else:
                        notes.append(
                            f"Skipped {app_bundle} (not created by scripts/install_launcher.py)."
                        )
    elif platform_key == "win32":
        targets = [eff_autostart_dir / WINDOWS_SHORTCUT_FILENAME]
        if not only_autostart:
            targets.extend(
                [
                    eff_desktop_dir / WINDOWS_SHORTCUT_FILENAME,
                    eff_app_dir / WINDOWS_SHORTCUT_FILENAME,
                ]
            )
        for target in targets:
            if target.exists() or target.is_symlink():
                if not dry_run:
                    target.unlink(missing_ok=True)
                removed.append(target)
    else:
        targets = [eff_autostart_dir / LINUX_DESKTOP_FILENAME]
        if not only_autostart:
            targets.extend(
                [
                    eff_desktop_dir / LINUX_DESKTOP_FILENAME,
                    eff_app_dir / LINUX_DESKTOP_FILENAME,
                ]
            )
        for target in targets:
            if target.exists() or target.is_symlink():
                if not dry_run:
                    target.unlink(missing_ok=True)
                removed.append(target)

    return LauncherInstallResult(
        platform_key=platform_key,
        action="remove-start-at-login" if only_autostart else "uninstall",
        dry_run=dry_run,
        removed_paths=tuple(removed),
        notes=tuple(notes),
    )


def _prompt_yes_no(prompt_text: str, *, default: bool = False, input_fn: Callable[[str], str] = input) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    try:
        answer = str(input_fn(f"{prompt_text}{suffix}") or "").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return default
    if not answer:
        return default
    return answer in ("y", "yes")


def _parse_port_arg(raw_value: str) -> int:
    try:
        parsed = int(str(raw_value).strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid port {raw_value!r}: expected 1..65535.") from exc
    if not (1 <= parsed <= 65535):
        raise argparse.ArgumentTypeError(f"Port {parsed} out of range (expected 1..65535).")
    return parsed


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a native local macOS/Windows/Linux launcher for Ebenezer Money pointing at "
            "this folder's live source code and .venv (zero Gatekeeper or SmartScreen warnings)."
        )
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Create .venv, install pinned requirements.lock (--no-deps), verify imports, and install launcher.",
    )
    desktop_group = parser.add_mutually_exclusive_group()
    desktop_group.add_argument(
        "--desktop",
        dest="desktop",
        action="store_true",
        default=None,
        help="Also add an Ebenezer Money shortcut/alias on your Desktop.",
    )
    desktop_group.add_argument(
        "--no-desktop",
        dest="desktop",
        action="store_false",
        help="Do not add a Desktop shortcut (install only in Applications / Start Menu).",
    )
    login_group = parser.add_mutually_exclusive_group()
    login_group.add_argument(
        "--start-at-login",
        dest="start_at_login",
        action="store_true",
        default=None,
        help="Also configure headless (--no-browser) background start when you log in.",
    )
    login_group.add_argument(
        "--no-start-at-login",
        dest="start_at_login",
        action="store_false",
        help="Do not configure automatic start at login.",
    )
    parser.add_argument(
        "--remove-start-at-login",
        action="store_true",
        help="Remove only the start-at-login entry while keeping the app icon.",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove all launcher, Desktop, and start-at-login files (never deletes your SQLite data).",
    )
    parser.add_argument(
        "--port",
        type=_parse_port_arg,
        default=None,
        help=f"Optional preferred TCP port (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Launch Ebenezer Money immediately after installing the launcher.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Skip interactive yes/no prompts during --setup (use explicit flags or defaults).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview target paths without creating or modifying files.",
    )
    parser.add_argument(
        "--platform",
        choices=SUPPORTED_PLATFORMS,
        default=None,
        help="Override target platform (primarily for testing).",
    )
    parser.add_argument("--app-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--desktop-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--autostart-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--venv-python", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(list(argv) if argv is not None else None)


def _print_result(res: LauncherInstallResult) -> None:
    prefix = "[dry-run] " if res.dry_run else ""
    if res.action in ("uninstall", "remove-start-at-login"):
        if res.removed_paths:
            print(f"{prefix}Removed Ebenezer Money launcher file(s):")
            for p in res.removed_paths:
                print(f"  - {p}")
        else:
            print(f"{prefix}No Ebenezer Money launcher files were found to remove.")
    else:
        print(f"\n{prefix}Ebenezer Money desktop launcher is ready ({res.platform_key}):")
        if res.primary_path is not None:
            print(f"  - App launcher:   {res.primary_path}")
        if res.desktop_path is not None:
            print(f"  - Desktop icon:   {res.desktop_path}")
        if res.autostart_path is not None:
            print(f"  - Start at login: {res.autostart_path} (runs quietly in the background)")
        print("  - Runs directly against your live source folder (no rebuild needed).")
        print("  - After editing Python code or network settings, open Settings -> Restart Server or Stop Server.")
    for warn in res.warnings:
        print(f"\nWARNING: {warn}")
    for note in res.notes:
        print(f"\n{note}")


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    input_fn: Callable[[str], str] = input,
    stdin_is_tty: Optional[bool] = None,
) -> int:
    args = _parse_args(argv)
    if args.uninstall and args.remove_start_at_login:
        raise SystemExit("Pass either --uninstall or --remove-start-at-login, not both.")

    if args.uninstall or args.remove_start_at_login:
        res = uninstall_launcher(
            platform_override=args.platform,
            only_autostart=bool(args.remove_start_at_login),
            dry_run=bool(args.dry_run),
            app_dir=args.app_dir,
            desktop_dir=args.desktop_dir,
            autostart_dir=args.autostart_dir,
        )
        _print_result(res)
        return 0

    include_desktop = args.desktop
    start_at_login = args.start_at_login
    is_tty = bool(sys.stdin.isatty()) if stdin_is_tty is None else bool(stdin_is_tty)

    if args.setup and not args.non_interactive and not args.dry_run and is_tty:
        if include_desktop is None:
            include_desktop = _prompt_yes_no(
                "Also add an Ebenezer Money shortcut on your Desktop?",
                default=False,
                input_fn=input_fn,
            )
        if start_at_login is None:
            start_at_login = _prompt_yes_no(
                "Start Ebenezer Money quietly in the background when you log in?",
                default=False,
                input_fn=input_fn,
            )

    res = install_launcher(
        repo_root=REPO_ROOT,
        platform_override=args.platform,
        setup_venv=bool(args.setup),
        include_desktop=bool(include_desktop),
        start_at_login=bool(start_at_login),
        port=args.port,
        dry_run=bool(args.dry_run),
        app_dir=args.app_dir,
        desktop_dir=args.desktop_dir,
        autostart_dir=args.autostart_dir,
        venv_python_override=args.venv_python,
    )
    _print_result(res)

    if args.launch and not args.dry_run and res.venv_python is not None:
        cmd = [str(res.venv_python), *_build_launch_args(port=args.port, no_browser=False)]
        if res.platform_key == "darwin" and res.primary_path is not None and sys.platform == "darwin":
            subprocess.Popen(["open", str(res.primary_path)])
        elif res.platform_key == "win32" and sys.platform == "win32":
            subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                creationflags=(
                    getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                ),
            )
        else:
            subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        raise SystemExit(1)
