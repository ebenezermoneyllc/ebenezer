"""Hermetic cross-platform tests for `scripts/install_launcher.py`."""

from __future__ import annotations

import os
from pathlib import Path
import plistlib
import shlex
import stat
import subprocess
import sys
from typing import List, Sequence

import pytest

from scripts import install_launcher as il


def _seed_fake_repo(base_dir: Path, *, platform_key: str) -> Tuple_Paths:
    repo = base_dir
    (repo / "ebenezer" / "static" / "brand").mkdir(parents=True, exist_ok=True)
    (repo / "ebenezer" / "__init__.py").write_text('__version__ = "0.11.0"\n', encoding="utf-8")
    (repo / "requirements.lock").write_text("fastapi==0.162.5\n", encoding="utf-8")
    (repo / "ebenezer" / "static" / "brand" / "ebenezer.icns").write_bytes(b"icns-test")
    (repo / "ebenezer" / "static" / "brand" / "ebenezer.ico").write_bytes(b"ico-test")
    (repo / "ebenezer" / "static" / "brand" / "icon-512.png").write_bytes(b"png-test")

    if platform_key == "win32":
        scripts_dir = repo / ".venv" / "Scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        py_cli = scripts_dir / "python.exe"
        py_gui = scripts_dir / "pythonw.exe"
        py_cli.write_bytes(b"exe")
        py_gui.write_bytes(b"exe")
        return repo, py_gui

    bin_dir = repo / ".venv" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py_bin = bin_dir / "python"
    if sys.platform != "win32":
        # Mirror real Python venvs where `.venv/bin/python` is a symlink to the base interpreter
        base_py = base_dir.parent / "_fake_system_python"
        base_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(base_py, 0o755)
        py_bin.symlink_to(base_py)
    else:
        py_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return repo, py_bin


Tuple_Paths = tuple[Path, Path]


def test_check_minimum_python_rejects_old_versions_and_accepts_312_plus() -> None:
    ok_mac39, msg_mac39 = il.check_minimum_python((3, 9, 6), platform_key="darwin")
    assert ok_mac39 is False
    assert "3.12+" in msg_mac39
    assert "/usr/bin/python3" in msg_mac39

    ok_311, msg_311 = il.check_minimum_python((3, 11, 9), platform_key="win32")
    assert ok_311 is False
    assert "3.12+" in msg_311
    assert "py -3 scripts\\install_launcher.py --setup" in msg_311

    ok_linux311, msg_linux311 = il.check_minimum_python((3, 11, 0), platform_key="linux")
    assert ok_linux311 is False
    assert "python3-venv" in msg_linux311

    ok_312, _ = il.check_minimum_python((3, 12, 0), platform_key="darwin")
    ok_314, _ = il.check_minimum_python((3, 14, 6), platform_key="linux")
    assert ok_312 is True
    assert ok_314 is True


def test_macos_install_app_bundle_desktop_launchagent_and_clean_uninstall(tmp_path: Path) -> None:
    repo, venv_py = _seed_fake_repo(tmp_path / "My Ebenezer Folder", platform_key="darwin")
    app_dir = tmp_path / "home" / "Applications"
    desktop_dir = tmp_path / "home" / "Desktop"
    agents_dir = tmp_path / "home" / "Library" / "LaunchAgents"

    res = il.install_launcher(
        repo_root=repo,
        platform_override="darwin",
        include_desktop=True,
        start_at_login=True,
        port=8091,
        app_dir=app_dir,
        desktop_dir=desktop_dir,
        autostart_dir=agents_dir,
        home_dir=tmp_path / "home",
        system_applications_dir=tmp_path / "SystemApplications",
    )

    assert res.platform_key == "darwin"
    assert res.primary_path == app_dir / "Ebenezer Money.app"
    assert res.desktop_path == desktop_dir / "Ebenezer Money.app"
    assert res.autostart_path == agents_dir / "com.ebenezermoney.server.plist"

    plist_data = plistlib.loads((res.primary_path / "Contents" / "Info.plist").read_bytes())
    assert plist_data["CFBundleIdentifier"] == il.MACOS_BUNDLE_ID
    assert plist_data["CFBundleDisplayName"] == "Ebenezer Money"
    assert plist_data["CFBundleShortVersionString"] == "0.11.0"
    assert plist_data["LSUIElement"] is True
    assert (res.primary_path / "Contents" / "Resources" / "ebenezer.icns").read_bytes() == b"icns-test"

    exe_path = res.primary_path / "Contents" / "MacOS" / "Ebenezer Money"
    assert exe_path.is_file()
    if sys.platform != "win32":
        assert bool(stat.S_IMODE(exe_path.stat().st_mode) & 0o111)
        syntax_chk = subprocess.run(["/bin/sh", "-n", str(exe_path)], capture_output=True, text=True, check=False)
        assert syntax_chk.returncode == 0, syntax_chk.stderr

    script_txt = exe_path.read_text(encoding="utf-8")
    preserved_venv_py = str(Path(os.path.abspath(str(venv_py))))
    assert str(repo.resolve()) in script_txt
    assert preserved_venv_py in script_txt
    assert "_fake_system_python" not in script_txt
    assert "--port 8091" in script_txt
    assert "-psn_*)" in script_txt
    assert "osascript" in script_txt

    if sys.platform == "darwin":
        assert subprocess.run(["plutil", "-lint", str(res.primary_path / "Contents" / "Info.plist")], capture_output=True, check=False).returncode == 0
        assert subprocess.run(["plutil", "-lint", str(res.autostart_path)], capture_output=True, check=False).returncode == 0
        # Verify the generated wrapper strips LaunchServices `-psn_*` args and forwards real args cleanly
        argv_out = tmp_path / "captured_argv.txt"
        target_base = venv_py.resolve()
        target_base.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {shlex.quote(str(argv_out))}\nexit 0\n",
            encoding="utf-8",
        )
        os.chmod(target_base, 0o755)
        env_run = os.environ.copy()
        env_run["EBENEZER_DATA_DIR"] = str(tmp_path / "run_data")
        run_proc = subprocess.run([str(exe_path), "-psn_0_99999", "--no-browser"], env=env_run, capture_output=True, text=True, check=False)
        assert run_proc.returncode == 0, run_proc.stderr
        forwarded = argv_out.read_text(encoding="utf-8").splitlines()
        assert forwarded == ["-m", "ebenezer", "--port", "8091", "--no-browser"]

    assert res.desktop_path.is_symlink()
    assert res.desktop_path.resolve() == res.primary_path.resolve()

    agent_data = plistlib.loads(res.autostart_path.read_bytes())
    assert agent_data["Label"] == il.MACOS_LAUNCHAGENT_LABEL
    assert agent_data["RunAtLoad"] is True
    assert agent_data["KeepAlive"] is False
    assert agent_data["ProgramArguments"][0] == preserved_venv_py
    assert "_fake_system_python" not in agent_data["ProgramArguments"][0]
    assert "--no-browser" in agent_data["ProgramArguments"]
    assert "8091" in agent_data["ProgramArguments"]

    # Remove only start-at-login first
    rem_login = il.uninstall_launcher(
        platform_override="darwin",
        only_autostart=True,
        app_dir=app_dir,
        desktop_dir=desktop_dir,
        autostart_dir=agents_dir,
        home_dir=tmp_path / "home",
    )
    assert res.autostart_path in rem_login.removed_paths
    assert not res.autostart_path.exists()
    assert res.primary_path.exists()
    assert res.desktop_path.is_symlink()

    # Full uninstall removes app bundle and desktop symlink cleanly
    rem_all = il.uninstall_launcher(
        platform_override="darwin",
        only_autostart=False,
        app_dir=app_dir,
        desktop_dir=desktop_dir,
        autostart_dir=agents_dir,
        home_dir=tmp_path / "home",
    )
    assert res.primary_path in rem_all.removed_paths
    assert res.desktop_path in rem_all.removed_paths
    assert not res.primary_path.exists()
    assert not res.desktop_path.exists()

    # Safety check: refuses to overwrite or delete a foreign app bundle
    foreign_app = app_dir / "Ebenezer Money.app"
    (foreign_app / "Contents").mkdir(parents=True, exist_ok=True)
    (foreign_app / "Contents" / "Info.plist").write_bytes(
        plistlib.dumps({"CFBundleIdentifier": "com.example.other-app"})
    )
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        il.install_launcher(
            repo_root=repo,
            platform_override="darwin",
            app_dir=app_dir,
            desktop_dir=desktop_dir,
            autostart_dir=agents_dir,
            home_dir=tmp_path / "home",
        )
    skip_res = il.uninstall_launcher(
        platform_override="darwin",
        app_dir=app_dir,
        desktop_dir=desktop_dir,
        autostart_dir=agents_dir,
        home_dir=tmp_path / "home",
    )
    assert foreign_app.exists()
    assert any("Skipped" in n for n in skip_res.notes)


def test_macos_prefers_writable_system_applications_and_cleans_user_duplicate(tmp_path: Path) -> None:
    repo, _ = _seed_fake_repo(tmp_path / "EbenezerMoney", platform_key="darwin")
    fake_home = tmp_path / "home"
    sys_apps = tmp_path / "SystemApplications"
    sys_apps.mkdir(parents=True)

    # First install into ~/Applications (when system_applications_dir is absent)
    user_res = il.install_launcher(
        repo_root=repo,
        platform_override="darwin",
        home_dir=fake_home,
        system_applications_dir=tmp_path / "NonExistentApps",
    )
    assert user_res.primary_path == fake_home / "Applications" / "Ebenezer Money.app"
    assert user_res.primary_path.is_dir()

    # Now install with writable /Applications -> installs to /Applications and cleans ~/Applications duplicate
    sys_res = il.install_launcher(
        repo_root=repo,
        platform_override="darwin",
        include_desktop=True,
        home_dir=fake_home,
        system_applications_dir=sys_apps,
    )
    assert sys_res.primary_path == sys_apps / "Ebenezer Money.app"
    assert sys_res.primary_path.is_dir()
    assert not user_res.primary_path.exists()
    assert sys_res.desktop_path == fake_home / "Desktop" / "Ebenezer Money.app"
    assert sys_res.desktop_path.resolve() == sys_res.primary_path.resolve()
    # Re-running against our own /Applications local launcher must NOT emit a frozen-DMG warning
    assert sys_res.warnings == ()


def test_macos_and_windows_path_warnings(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    downloads_repo = fake_home / "Downloads" / "ebenezer-v0.11.0"
    downloads_repo.mkdir(parents=True)
    sys_apps = tmp_path / "Applications"
    (sys_apps / "Ebenezer Money.app").mkdir(parents=True)

    mac_warns = il.collect_path_warnings(
        downloads_repo,
        "darwin",
        home_dir=fake_home,
        system_applications_dir=sys_apps,
        start_at_login=True,
    )
    assert any("Downloads" in w for w in mac_warns)
    assert any("frozen .dmg" in w for w in mac_warns)

    clean_repo = fake_home / "EbenezerMoney"
    clean_repo.mkdir(parents=True)
    assert (
        il.collect_path_warnings(
            clean_repo,
            "darwin",
            home_dir=fake_home,
            system_applications_dir=tmp_path / "EmptyApps",
        )
        == []
    )

    onedrive_repo = tmp_path / "OneDrive" / "EbenezerMoney"
    onedrive_repo.mkdir(parents=True)
    win_warns = il.collect_path_warnings(onedrive_repo, "win32", home_dir=fake_home)
    assert any("OneDrive" in w for w in win_warns)


def test_windows_install_prefers_pythonw_escapes_powershell_and_uninstalls(tmp_path: Path) -> None:
    repo, pyw = _seed_fake_repo(tmp_path / "OneDrive" / "O'Connor's Finance", platform_key="win32")
    start_menu = tmp_path / "StartMenu"
    desktop_dir = tmp_path / "Desktop"
    startup_dir = tmp_path / "Startup"
    ps_calls: List[Sequence[str]] = []

    def fake_runner(cmd: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        ps_calls.append(list(cmd))
        # Simulate PowerShell creating the target .lnk path parsed from CreateShortcut('...')
        script_text = str(cmd[-1])
        marker = "CreateShortcut('"
        idx = script_text.index(marker) + len(marker)
        end_idx = script_text.index("'); $Shortcut.TargetPath", idx)
        raw_path = script_text[idx:end_idx].replace("''", "'")
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        Path(raw_path).write_bytes(b"lnk")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    res = il.install_launcher(
        repo_root=repo,
        platform_override="win32",
        include_desktop=True,
        start_at_login=True,
        app_dir=start_menu,
        desktop_dir=desktop_dir,
        autostart_dir=startup_dir,
        home_dir=tmp_path,
        runner=fake_runner,
    )

    assert res.venv_python == pyw.resolve()
    assert len(ps_calls) == 3
    assert any("OneDrive" in w for w in res.warnings)
    joined_ps = "\n".join(str(c[-1]) for c in ps_calls)
    assert "O''Connor''s Finance" in joined_ps
    assert "pythonw.exe" in joined_ps
    assert "ebenezer.ico,0" in joined_ps
    assert "-m ebenezer --no-browser" in str(ps_calls[2][-1])

    rem = il.uninstall_launcher(
        platform_override="win32",
        app_dir=start_menu,
        desktop_dir=desktop_dir,
        autostart_dir=startup_dir,
        home_dir=tmp_path,
    )
    assert len(rem.removed_paths) == 3
    assert not (start_menu / il.WINDOWS_SHORTCUT_FILENAME).exists()
    assert not (desktop_dir / il.WINDOWS_SHORTCUT_FILENAME).exists()
    assert not (startup_dir / il.WINDOWS_SHORTCUT_FILENAME).exists()


def test_linux_install_writes_valid_desktop_entries_and_uninstalls(tmp_path: Path) -> None:
    repo, venv_py = _seed_fake_repo(tmp_path / "My Finance App", platform_key="linux")
    apps_dir = tmp_path / "applications"
    desktop_dir = tmp_path / "Desktop"
    autostart_dir = tmp_path / "autostart"

    res = il.install_launcher(
        repo_root=repo,
        platform_override="linux",
        include_desktop=True,
        start_at_login=True,
        port=8123,
        app_dir=apps_dir,
        desktop_dir=desktop_dir,
        autostart_dir=autostart_dir,
        home_dir=tmp_path,
    )

    app_entry = (apps_dir / il.LINUX_DESKTOP_FILENAME).read_text(encoding="utf-8")
    preserved_venv_py = str(Path(os.path.abspath(str(venv_py))))
    assert "[Desktop Entry]" in app_entry
    assert "Terminal=false" in app_entry
    assert f'"{preserved_venv_py}" -m ebenezer --port 8123' in app_entry
    assert "_fake_system_python" not in app_entry
    assert f"Icon={(repo / 'ebenezer' / 'static' / 'brand' / 'icon-512.png').resolve()}" in app_entry

    autostart_entry = (autostart_dir / il.LINUX_DESKTOP_FILENAME).read_text(encoding="utf-8")
    assert "--no-browser" in autostart_entry

    if sys.platform != "win32":
        assert bool(stat.S_IMODE((desktop_dir / il.LINUX_DESKTOP_FILENAME).stat().st_mode) & 0o111)

    rem = il.uninstall_launcher(
        platform_override="linux",
        app_dir=apps_dir,
        desktop_dir=desktop_dir,
        autostart_dir=autostart_dir,
        home_dir=tmp_path,
    )
    assert len(rem.removed_paths) == 3
    assert not (apps_dir / il.LINUX_DESKTOP_FILENAME).exists()
    assert not (desktop_dir / il.LINUX_DESKTOP_FILENAME).exists()
    assert not (autostart_dir / il.LINUX_DESKTOP_FILENAME).exists()


def test_dry_run_writes_nothing_and_setup_interactive_prompts_honored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_dir = tmp_path / "Apps"
    desktop_dir = tmp_path / "Desktop"
    autostart_dir = tmp_path / "Autostart"

    rc = il.main(
        [
            "--dry-run",
            "--platform",
            "linux",
            "--desktop",
            "--start-at-login",
            "--app-dir",
            str(app_dir),
            "--desktop-dir",
            str(desktop_dir),
            "--autostart-dir",
            str(autostart_dir),
        ],
        stdin_is_tty=False,
    )
    assert rc == 0
    assert not app_dir.exists()
    assert not desktop_dir.exists()
    assert not autostart_dir.exists()

    captured: dict[str, object] = {}

    def fake_install_launcher(**kwargs: object) -> il.LauncherInstallResult:
        captured.update(kwargs)
        return il.LauncherInstallResult(platform_key="linux", action="install", dry_run=False)

    monkeypatch.setattr(il, "install_launcher", fake_install_launcher)
    answers = iter(["y", "yes"])
    rc_prompt = il.main(
        ["--setup", "--platform", "linux"],
        input_fn=lambda _p: next(answers),
        stdin_is_tty=True,
    )
    assert rc_prompt == 0
    assert captured["setup_venv"] is True
    assert captured["include_desktop"] is True
    assert captured["start_at_login"] is True

    captured.clear()
    rc_non_int = il.main(
        ["--setup", "--non-interactive", "--platform", "linux"],
        input_fn=lambda _p: (_ for _ in ()).throw(AssertionError("Must not prompt when --non-interactive")),
        stdin_is_tty=True,
    )
    assert rc_non_int == 0
    assert captured["include_desktop"] is False
    assert captured["start_at_login"] is False
