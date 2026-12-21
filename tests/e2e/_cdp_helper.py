"""
Persistent Python <-> Node NDJSON Chrome DevTools Protocol (CDP) bridge and live Uvicorn harness.
Uses zero external Python browser dependencies (relies on local Chrome + Node v22+ native WebSocket).
"""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Set
import urllib.error
from urllib.parse import urlsplit
import urllib.request
import uuid

import pytest
import uvicorn

DRIVER_MJS_PATH = Path(__file__).resolve().parent / "_cdp_driver.mjs"


@dataclass(frozen=True)
class ViewportSpec:
    width: int
    height: int
    device_scale_factor: float = 1.0
    mobile: bool = False


DESKTOP_VIEWPORT = ViewportSpec(1440, 960, 1.0, False)
MOBILE_VIEWPORT = ViewportSpec(375, 812, 2.0, True)
NARROW_MOBILE_VIEWPORT = ViewportSpec(320, 568, 2.0, True)


def find_chrome_binary() -> Optional[str]:
    mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if mac_chrome.is_file():
        return str(mac_chrome)
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def find_node_binary() -> Optional[str]:
    hb_node = Path("/opt/homebrew/bin/node")
    if hb_node.is_file():
        return str(hb_node)
    return shutil.which("node")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class CdpBridgeError(RuntimeError):
    """Raised when the Node CDP driver returns an error or disconnects unexpectedly."""


class LiveAppServer:
    """In-process single-worker threaded Uvicorn ASGI server bound to 127.0.0.1."""

    def __init__(self, asgi_app: Any) -> None:
        self._app = asgi_app
        self.port: int = 0
        self.base_url: str = ""
        self._server: Optional[uvicorn.Server] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, timeout_s: float = 10.0) -> "LiveAppServer":
        last_err: Optional[Exception] = None
        for _ in range(3):
            port = _free_port()
            config = uvicorn.Config(
                self._app,
                host="127.0.0.1",
                port=port,
                log_level="error",
                workers=1,
            )
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, daemon=True, name=f"eb-uvicorn-{port}")
            thread.start()

            deadline = time.monotonic() + timeout_s
            ready_url = f"http://127.0.0.1:{port}/api/state/revision"
            while time.monotonic() < deadline:
                if not thread.is_alive():
                    last_err = RuntimeError(f"Uvicorn thread on port {port} exited prematurely.")
                    break
                try:
                    with urllib.request.urlopen(ready_url, timeout=0.5) as resp:
                        if resp.status == 200:
                            self.port = port
                            self.base_url = f"http://127.0.0.1:{port}"
                            self._server = server
                            self._thread = thread
                            return self
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.05)
            else:
                server.should_exit = True
                thread.join(timeout=2.0)
                last_err = TimeoutError(f"Timed out waiting for Uvicorn on port {port}: {last_err}")
        raise RuntimeError(f"Failed to start LiveAppServer after retries: {last_err}")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._server = None
        self._thread = None


class CdpBrowser:
    """
    Persistent Python <-> Node NDJSON CDP controller for headless Google Chrome.
    Terminates Chrome before stopping Uvicorn to avoid teardown polling noise.
    """

    def __init__(self, base_url: str, tmp_dir: Path) -> None:
        chrome_bin = find_chrome_binary()
        node_bin = find_node_binary()
        if not chrome_bin or not node_bin:
            pytest.skip("Headless Google Chrome or Node.js is not available in this environment.")

        self.base_url = base_url.rstrip("/")
        self._chrome_bin = chrome_bin
        self._node_bin = node_bin
        self._profile_dir = tmp_dir / f"chrome_profile_{uuid.uuid4().hex[:8]}"
        self._profile_dir.mkdir(parents=True, exist_ok=True)
        self._chrome_proc: Optional[subprocess.Popen[bytes]] = None
        self._node_proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()
        self._cmd_seq = 1
        self._captured_errors: List[Dict[str, Any]] = []
        self._closed = False
        self._viewport: ViewportSpec = DESKTOP_VIEWPORT

    def start(self, timeout_s: float = 25.0) -> "CdpBrowser":
        cdp_port: Optional[int] = None
        for attempt in range(2):
            if attempt > 0:
                self.close()
                self._closed = False
                self._profile_dir = self._profile_dir.parent / f"chrome_profile_{uuid.uuid4().hex[:8]}"
                self._profile_dir.mkdir(parents=True, exist_ok=True)
            self._profile_dir.mkdir(parents=True, exist_ok=True)
            downloads_dir = self._profile_dir / "downloads"
            downloads_dir.mkdir(parents=True, exist_ok=True)
            default_dir = self._profile_dir / "Default"
            default_dir.mkdir(parents=True, exist_ok=True)
            (default_dir / "Preferences").write_text(
                json.dumps(
                    {
                        "download": {
                            "default_directory": str(downloads_dir),
                            "directory_upgrade": True,
                            "prompt_for_download": False,
                        }
                    }
                ),
                encoding="utf-8",
            )
            self._chrome_proc = subprocess.Popen(
                [
                    self._chrome_bin,
                    "--headless=new",
                    "--remote-debugging-port=0",
                    "--remote-allow-origins=*",
                    f"--user-data-dir={self._profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-default-apps",
                    "--disable-extensions",
                    "--mute-audio",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--no-proxy-server",
                    "--disable-gpu",
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            active_port_file = self._profile_dir / "DevToolsActivePort"
            attempt_deadline = time.monotonic() + timeout_s
            while time.monotonic() < attempt_deadline:
                if self._chrome_proc is not None and self._chrome_proc.poll() is not None:
                    code = self._chrome_proc.returncode
                    if attempt == 0:
                        break
                    self.close()
                    raise RuntimeError(f"Chrome exited early with code {code}")
                if active_port_file.is_file():
                    lines = active_port_file.read_text(encoding="utf-8", errors="replace").splitlines()
                    if len(lines) >= 2 and lines[0].strip().isdigit() and lines[1].strip():
                        cdp_port = int(lines[0].strip())
                        break
                time.sleep(0.05)
            if cdp_port is not None:
                break
        if not cdp_port:
            self.close()
            raise TimeoutError("Timed out waiting for Chrome DevToolsActivePort file.")

        deadline = time.monotonic() + min(timeout_s, 15.0)

        ws_url: Optional[str] = None
        while time.monotonic() < deadline:
            if self._chrome_proc.poll() is not None:
                code = self._chrome_proc.returncode
                self.close()
                raise RuntimeError(f"Chrome exited while discovering target: {code}")
            try:
                raw = urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=0.5).read()
                targets = json.loads(raw)
                page_targets = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                chosen = page_targets[0] if page_targets else (targets[0] if targets else None)
                if chosen and chosen.get("webSocketDebuggerUrl"):
                    ws_url = str(chosen["webSocketDebuggerUrl"])
                    break
            except Exception:
                time.sleep(0.05)

        if not ws_url:
            self.close()
            raise TimeoutError("Failed to discover headless Chrome page WebSocketDebuggerUrl.")

        self._node_proc = subprocess.Popen(
            [self._node_bin, str(DRIVER_MJS_PATH), ws_url],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._node_proc.stdout is not None
        ready_line = self._node_proc.stdout.readline()
        if not ready_line:
            err_txt = self._node_proc.stderr.read() if self._node_proc.stderr else ""
            self.close()
            raise RuntimeError(f"Node CDP driver failed to start: {err_txt}")
        ready_msg = json.loads(ready_line)
        if not ready_msg.get("ready"):
            self.close()
            raise RuntimeError(f"Unexpected Node CDP driver handshake: {ready_msg}")
        downloads_dir = self._profile_dir / "downloads"
        downloads_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._send(
                {
                    "op": "cdp",
                    "method": "Page.setDownloadBehavior",
                    "params": {
                        "behavior": "allow",
                        "downloadPath": str(downloads_dir),
                    },
                }
            )
        except Exception:
            pass
        return self

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._node_proc is not None:
            try:
                if self._node_proc.poll() is None and self._node_proc.stdin is not None:
                    self._node_proc.stdin.write(json.dumps({"id": 999999, "op": "close"}) + "\n")
                    self._node_proc.stdin.flush()
                    self._node_proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._node_proc.kill()
                    self._node_proc.wait(timeout=2.0)
                except Exception:
                    pass
            self._node_proc = None

        if self._chrome_proc is not None:
            try:
                if self._chrome_proc.poll() is None:
                    self._chrome_proc.terminate()
                    self._chrome_proc.wait(timeout=5.0)
            except Exception:
                try:
                    self._chrome_proc.kill()
                    self._chrome_proc.wait(timeout=2.0)
                except Exception:
                    pass
            self._chrome_proc = None

        shutil.rmtree(self._profile_dir, ignore_errors=True)

    def _send(self, payload: Dict[str, Any]) -> Any:
        if self._node_proc is None or self._node_proc.poll() is not None:
            raise CdpBridgeError("Node CDP bridge is not running.")
        assert self._node_proc.stdin is not None and self._node_proc.stdout is not None
        with self._lock:
            cmd_id = self._cmd_seq
            self._cmd_seq += 1
            msg = dict(payload)
            msg["id"] = cmd_id
            self._node_proc.stdin.write(json.dumps(msg) + "\n")
            self._node_proc.stdin.flush()
            raw = self._node_proc.stdout.readline()
            if not raw:
                stderr_txt = self._node_proc.stderr.read() if self._node_proc.stderr else ""
                raise CdpBridgeError(f"Node CDP bridge closed stdout unexpectedly. stderr={stderr_txt}")
            resp = json.loads(raw)
            if not resp.get("ok"):
                raise CdpBridgeError(resp.get("error", "Unknown CDP error"))
            return resp.get("result")

    def drain_errors(self) -> List[Dict[str, Any]]:
        res = self._send({"op": "drainEvents"}) or {}
        new_errs = list(res.get("errors", []))
        self._captured_errors.extend(new_errs)
        out = list(self._captured_errors)
        self._captured_errors.clear()
        return out

    def assert_clean(self, label: str = "") -> None:
        errors = self.drain_errors()
        if errors:
            prefix = f"[{label}] " if label else ""
            raise AssertionError(
                f"{prefix}Unexpected browser console/JS/network errors:\n"
                + json.dumps(errors, indent=2)
            )

    @contextmanager
    def allow_http_errors(
        self,
        *,
        statuses: Iterable[int],
        url_contains: str = "/api/",
        require_match: bool = True,
    ):
        self.assert_clean("pre-allow_http_errors")
        allowed_set: Set[int] = {int(s) for s in statuses}
        matched: List[Dict[str, Any]] = []
        try:
            yield matched
        finally:
            errs = self.drain_errors()
            unexpected: List[Dict[str, Any]] = []
            for err in errs:
                if (
                    err.get("kind") == "http_error"
                    and int(err.get("status", 0)) in allowed_set
                    and url_contains in str(err.get("url", ""))
                ):
                    matched.append(err)
                else:
                    unexpected.append(err)
            if unexpected:
                raise AssertionError(
                    "Unexpected errors inside allow_http_errors:\n" + json.dumps(unexpected, indent=2)
                )
            if require_match and not matched:
                raise AssertionError(
                    f"Expected at least one HTTP {sorted(allowed_set)} matching '{url_contains}', got none."
                )

    def eval_js(self, expression: str, *, await_promise: bool = False) -> Any:
        return self._send(
            {"op": "eval", "expression": expression, "awaitPromise": await_promise}
        )

    def set_viewport(self, viewport: ViewportSpec) -> None:
        self._viewport = viewport
        self._send(
            {
                "op": "setViewport",
                "width": viewport.width,
                "height": viewport.height,
                "deviceScaleFactor": viewport.device_scale_factor,
                "mobile": viewport.mobile,
            }
        )
        self.wait_for(
            f"""(() => {{
                if (location.href === 'about:blank') return true;
                if (document.documentElement.scrollWidth > {viewport.width}) return true;
                if (window.visualViewport) {{
                    return Math.round(window.visualViewport.width) === {viewport.width}
                        && Math.round(window.visualViewport.height) === {viewport.height};
                }}
                return document.documentElement.clientWidth === {viewport.width}
                    && document.documentElement.clientHeight === {viewport.height};
            }})()""",
            desc=f"viewport {viewport.width}x{viewport.height}",
        )

    def _wait_app_ready(self, label: str) -> None:
        self.wait_for(
            """(() => {
                const grid = document.getElementById('dashboard-grid');
                const reports = document.getElementById('reports-panel');
                const guides = document.getElementById('guides-panel');
                const settings = document.getElementById('settings-extras');
                const hasContent = Boolean(
                    (grid && grid.children.length > 0) ||
                    (reports && !reports.hidden && reports.children.length > 0) ||
                    (guides && !guides.hidden && guides.children.length > 0) ||
                    (settings && !settings.hidden)
                );
                return document.readyState === 'complete' && Boolean(window.WC) && hasContent;
            })()""",
            timeout_s=90.0,
            desc=f"app ready at {label}",
        )
        self.wait_idle()

    def _dismiss_onboarding_if_open(self) -> None:
        self.eval_js(
            """(() => {
                const dlg = document.getElementById('welcome-wizard-dialog');
                if (dlg && dlg.open && typeof dlg.close === 'function') {
                    dlg.close();
                    return true;
                }
                return false;
            })()"""
        )

    def reload(
        self,
        *,
        wait_ready: bool = True,
        ignore_cache: bool = True,
        dismiss_onboarding: bool = True,
    ) -> None:
        self._send({"op": "reload", "ignoreCache": ignore_cache})
        if wait_ready:
            self._wait_app_ready("reload")
            if dismiss_onboarding:
                self._dismiss_onboarding_if_open()

    def goto(
        self,
        path: str = "/",
        *,
        wait_ready: bool = True,
        reload: bool = False,
        dismiss_onboarding: bool = True,
    ) -> None:
        target = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        prev_url = self.eval_js("location.href")
        nav_res = self._send({"op": "goto", "url": target}) or {}
        if nav_res.get("sameDocument") and prev_url != target:
            target_frag = urlsplit(target).fragment
            if target_frag:
                expected_hashes = {f"#{target_frag}"}
                clean_frag = target_frag.lstrip("/").split("?", 1)[0].strip().rstrip("/").lower()
                if clean_frag == "portfolio":
                    expected_hashes.add("#portfolios")
                elif clean_frag == "retirement":
                    expected_hashes.add("#projections")
                self.wait_for(
                    f"location.href === {json.dumps(target)} || "
                    f"{json.dumps(sorted(expected_hashes))}.includes(location.hash)",
                    desc=f"same-document navigation to {target}",
                )
            else:
                self.wait_for(
                    f"location.href === {json.dumps(target)}",
                    desc=f"same-document navigation to {target}",
                )
        if reload or (nav_res.get("sameDocument") and prev_url == target):
            self._send({"op": "reload", "ignoreCache": True})
        if wait_ready:
            self._wait_app_ready(path)
            if dismiss_onboarding:
                self._dismiss_onboarding_if_open()

    def wait_for(
        self,
        predicate_js: str,
        *,
        timeout_s: float = 10.0,
        poll_interval_s: float = 0.04,
        desc: str = "predicate",
    ) -> Any:
        deadline = time.monotonic() + timeout_s
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            try:
                val = self.eval_js(f"Boolean({predicate_js})")
                if val:
                    return val
            except Exception as exc:
                last_err = exc
            time.sleep(poll_interval_s)
        diag = ""
        try:
            diag = self.eval_js(
                "JSON.stringify({readyState: document.readyState, hash: location.hash, "
                "busy: document.getElementById('global-busy-banner')?.hidden, "
                "inFlight: window.__wcInFlightFetches})"
            )
        except Exception:
            pass
        raise TimeoutError(
            f"Timed out after {timeout_s}s waiting for {desc}. diag={diag} last_err={last_err}"
        )

    def wait_idle(self, timeout_s: float = 90.0) -> None:
        self.wait_for(
            """(() => {
                const busy = document.getElementById('global-busy-banner');
                const tabs = document.querySelector('.app-tabs');
                const main = document.querySelector('.app-main');
                const busyClear = !busy || busy.hidden === true;
                const notInert = (!tabs || !tabs.inert) && (!main || !main.inert);
                const netIdle = (window.__wcInFlightFetches || 0) === 0;
                return busyClear && notInert && netIdle;
            })()""",
            timeout_s=timeout_s,
            desc="UI & network idle",
        )

    def click(self, selector: str, *, allow_occluded: bool = False) -> None:
        self._send({"op": "click", "selector": selector, "allowOccluded": allow_occluded})
        self.wait_idle()

    def click_point(self, x: float, y: float) -> None:
        px = float(x)
        py = float(y)
        self._send(
            {
                "op": "cdp",
                "method": "Input.dispatchMouseEvent",
                "params": {"type": "mouseMoved", "x": px, "y": py, "button": "none"},
            }
        )
        self._send(
            {
                "op": "cdp",
                "method": "Input.dispatchMouseEvent",
                "params": {
                    "type": "mousePressed",
                    "x": px,
                    "y": py,
                    "button": "left",
                    "clickCount": 1,
                },
            }
        )
        self._send(
            {
                "op": "cdp",
                "method": "Input.dispatchMouseEvent",
                "params": {
                    "type": "mouseReleased",
                    "x": px,
                    "y": py,
                    "button": "left",
                    "clickCount": 1,
                },
            }
        )
        self.wait_idle()

    def press_key(self, key: str, *, code: Optional[str] = None, key_code: int = 0) -> None:
        self._send(
            {
                "op": "key",
                "key": key,
                "code": code or key,
                "windowsVirtualKeyCode": key_code,
            }
        )
        self.wait_idle()

    def set_value(self, selector: str, value: str, *, fire_change: bool = True) -> None:
        sel_js = json.dumps(selector)
        val_js = json.dumps(value)
        res = self.eval_js(
            f"""(() => {{
                const el = document.querySelector({sel_js});
                if (!el) return "missing";
                el.focus();
                if (el.type === "checkbox") {{
                    el.checked = Boolean({val_js} === "true" || {val_js} === "1");
                }} else {{
                    el.value = {val_js};
                    if (el.tagName === "SELECT" && (el.value !== {val_js} || el.selectedIndex === -1)) {{
                        return "option-missing:" + {val_js};
                    }}
                }}
                el.dispatchEvent(new Event("input", {{ bubbles: true }}));
                if ({json.dumps(fire_change)}) {{
                    el.dispatchEvent(new Event("change", {{ bubbles: true }}));
                }}
                return "ok";
            }})()"""
        )
        assert res == "ok", f"Failed to set_value on {selector}: {res}"
        self.wait_idle()

    def navigate_tab(self, tab_id: str) -> str:
        """Clicks the tab matching `tab_id` (or label), waits idle, and returns active tab id."""
        tid_js = json.dumps(tab_id.lower())
        selector = self.eval_js(
            f"""(() => {{
                const want = {tid_js};
                const btns = Array.from(document.querySelectorAll('[role="tab"]'));
                const match = btns.find((b) => {{
                    const dt = (b.dataset.tab || b.dataset.appTab || "").toLowerCase();
                    const txt = (b.textContent || "").trim().toLowerCase();
                    return dt === want || txt === want || b.id === ("app-tab-" + want);
                }});
                if (!match) return null;
                return match.id ? ("#" + match.id) : `[role="tab"][data-tab="${{match.dataset.tab || want}}"]`;
            }})()"""
        )
        assert selector, f"Tab '{tab_id}' not found in [role='tab'] list"
        needs_drawer = self.eval_js(
            """(() => {
                const btn = document.getElementById("btn-mobile-menu");
                const drawer = document.getElementById("app-mobile-nav-panel");
                if (!btn || !drawer) return false;
                const r = btn.getBoundingClientRect();
                return r.width > 0 && r.height > 0 && !drawer.matches(":popover-open");
            })()"""
        )
        if needs_drawer:
            self.click("#btn-mobile-menu")
        self.click(selector)
        self.wait_for(
            f"""(() => {{
                const el = document.querySelector({json.dumps(selector)});
                return el && el.getAttribute("aria-selected") === "true";
            }})()""",
            desc=f"tab {tab_id} selected",
        )
        return tab_id

    def get_fetch_log(self) -> List[Dict[str, Any]]:
        return list(self.eval_js("window.__wcFetchHistory || []") or [])

    def clear_fetch_log(self) -> None:
        self.eval_js("window.__wcFetchHistory = []; true;")

    def assert_no_horizontal_overflow(self, label: str = "") -> None:
        target_w = int(self._viewport.width)
        report = self.eval_js(
            f"""(() => {{
                const targetW = {target_w};
                const winW = window.innerWidth;
                const clientW = document.documentElement.clientWidth;
                const docW = document.documentElement.scrollWidth;
                const dialogs = Array.from(document.querySelectorAll("dialog[open]")).map((d) => {{
                    const r = d.getBoundingClientRect();
                    return {{
                        id: d.id || "(no-id)",
                        scrollWidth: d.scrollWidth,
                        clientWidth: d.clientWidth,
                        left: r.left,
                        right: r.right,
                        targetW,
                    }};
                }});
                const hiddenLeaks = Array.from(document.querySelectorAll("[hidden]"))
                    .filter((el) => getComputedStyle(el).display !== "none")
                    .map((el) => el.tagName + (el.id ? "#" + el.id : ""));
                return {{ targetW, winW, clientW, docW, overflow: Math.max(docW, winW) - targetW, dialogs, hiddenLeaks }};
            }})()"""
        )
        prefix = f"[{label}] " if label else ""
        assert report["docW"] <= report["targetW"], (
            f"{prefix}Page horizontal overflow detected: scrollWidth={report['docW']} > viewportWidth={report['targetW']} (clientWidth={report['clientW']})"
        )
        assert report["winW"] <= report["targetW"], (
            f"{prefix}Layout viewport expanded due to overflow: innerWidth={report['winW']} > viewportWidth={report['targetW']}"
        )
        for d in report["dialogs"]:
            assert d["scrollWidth"] <= d["clientWidth"] + 1, (
                f"{prefix}Dialog #{d['id']} horizontal overflow: scrollWidth={d['scrollWidth']} > clientWidth={d['clientWidth']}"
            )
            assert d["left"] >= -1 and d["right"] <= d["targetW"] + 1, (
                f"{prefix}Dialog #{d['id']} clips outside viewport: [{d['left']}, {d['right']}] vs [0, {d['targetW']}]"
            )
        assert report["hiddenLeaks"] == [], (
            f"{prefix}[hidden] elements visible with display != none: {report['hiddenLeaks']}"
        )

    def assert_single_line_iso_dates(
        self, selector: str = ".register-date-cell, #register-tx-tbody tr > :first-child"
    ) -> int:
        res = self.eval_js(
            f"""(() => {{
                const cells = Array.from(document.querySelectorAll({json.dumps(selector)}));
                const isoRe = /^\\d{{4}}-\\d{{2}}-\\d{{2}}$/;
                const checked = [];
                const failures = [];
                for (const cell of cells) {{
                    const txt = (cell.textContent || "").trim();
                    if (!isoRe.test(txt)) continue;
                    const style = getComputedStyle(cell);
                    const range = document.createRange();
                    let rectsCount = 0;
                    let maxRectH = 0;
                    const walker = document.createTreeWalker(cell, NodeFilter.SHOW_TEXT);
                    let node;
                    while ((node = walker.nextNode())) {{
                        if (node.textContent && node.textContent.trim()) {{
                            range.selectNodeContents(node);
                            const rects = range.getClientRects();
                            rectsCount += rects.length;
                            for (const r of rects) maxRectH = Math.max(maxRectH, r.height);
                        }}
                    }}
                    const lh = parseFloat(style.lineHeight) || 20;
                    checked.push(txt);
                    if (style.whiteSpace !== "nowrap" || rectsCount !== 1 || maxRectH > lh * 1.45) {{
                        failures.push({{
                            txt,
                            whiteSpace: style.whiteSpace,
                            overflowWrap: style.overflowWrap,
                            rectsCount,
                            maxRectH,
                            lineHeight: lh,
                        }});
                    }}
                }}
                return {{ checkedCount: checked.length, failures }};
            }})()"""
        )
        assert res["checkedCount"] > 0, f"Expected >= 1 ISO date cell matching '{selector}', found 0"
        assert res["failures"] == [], f"Wrapped or non-nowrap ISO date cells: {res['failures']}"
        return int(res["checkedCount"])

    def verify_popover_toggle(self, trigger_selector: str) -> None:
        """Verifies native [popover='auto'] open, viewport containment, and light-dismiss."""
        sel_js = json.dumps(trigger_selector)
        info = self.eval_js(
            f"""(() => {{
                const btn = document.querySelector({sel_js});
                if (!btn) return {{ ok: false, error: "Trigger not found" }};
                const targetId = btn.getAttribute("popovertarget");
                if (!targetId) return {{ ok: false, error: "Missing popovertarget attribute" }};
                const pop = document.getElementById(targetId);
                if (!pop) return {{ ok: false, error: "Popover target element missing: #" + targetId }};
                return {{
                    ok: true,
                    targetId,
                    popoverAttr: pop.getAttribute("popover"),
                    initiallyOpen: pop.matches(":popover-open"),
                }};
            }})()"""
        )
        assert info["ok"], info.get("error")
        assert info["popoverAttr"] == "auto", f"Expected popover='auto', got {info['popoverAttr']}"
        assert not info["initiallyOpen"], "Popover should initially be closed"

        self.click(trigger_selector)
        pop_id = info["targetId"]
        self.wait_for(
            f"document.getElementById({json.dumps(pop_id)}).matches(':popover-open')",
            desc=f"popover #{pop_id} open",
        )
        target_w = int(self._viewport.width)
        target_h = int(self._viewport.height)
        bounds = self.eval_js(
            f"""(() => {{
                const p = document.getElementById({json.dumps(pop_id)});
                const r = p.getBoundingClientRect();
                return {{
                    left: r.left,
                    right: r.right,
                    top: r.top,
                    bottom: r.bottom,
                    width: r.width,
                    height: r.height,
                    scrollWidth: p.scrollWidth,
                    clientWidth: p.clientWidth,
                    winW: {target_w},
                    winH: {target_h},
                    text: (p.textContent || "").trim(),
                }};
            }})()"""
        )
        assert bounds["width"] > 0 and bounds["height"] > 0, f"Empty popover bounds: {bounds}"
        assert bounds["left"] >= -1 and bounds["right"] <= bounds["winW"] + 1, (
            f"Popover #{pop_id} overflows horizontal viewport: {bounds}"
        )
        assert bounds["top"] >= -1 and bounds["bottom"] <= bounds["winH"] + 1, (
            f"Popover #{pop_id} overflows vertical viewport: {bounds}"
        )
        assert bounds["scrollWidth"] <= bounds["clientWidth"] + 1, (
            f"Popover #{pop_id} internal scrollWidth overflow: {bounds}"
        )

        self.press_key("Escape", code="Escape", key_code=27)
        self.wait_for(
            f"!document.getElementById({json.dumps(pop_id)}).matches(':popover-open')",
            desc=f"popover #{pop_id} light-dismiss",
        )

    def verify_accordion_toggle(
        self,
        details_selector: str,
        *,
        expected_initial_open: Optional[bool] = None,
    ) -> None:
        sel_js = json.dumps(details_selector)
        before = self.eval_js(
            f"""(() => {{
                const d = document.querySelector({sel_js});
                if (!d) return null;
                return {{ open: Boolean(d.open), height: d.getBoundingClientRect().height, cls: d.className }};
            }})()"""
        )
        assert before is not None, f"Accordion not found: {details_selector}"
        if expected_initial_open is not None:
            assert before["open"] is expected_initial_open, (
                f"Expected {details_selector}.open={expected_initial_open}, got {before['open']}"
            )

        self.click(f"{details_selector} > summary")
        after = self.eval_js(
            f"""(() => {{
                const d = document.querySelector({sel_js});
                return {{ open: Boolean(d.open), height: d.getBoundingClientRect().height }};
            }})()"""
        )
        assert after["open"] is (not before["open"]), f"Accordion {details_selector} did not toggle"
        if after["open"]:
            assert after["height"] > before["height"], f"Opened accordion did not grow: {before} -> {after}"
        else:
            assert after["height"] < before["height"], f"Closed accordion did not shrink: {before} -> {after}"
        self.assert_no_horizontal_overflow(f"accordion {details_selector}")

        # Restore original state
        self.click(f"{details_selector} > summary")
        restored = self.eval_js(f"Boolean(document.querySelector({sel_js}).open)")
        assert restored is before["open"]

    def wait_for_plotly_mounted(self, host_selector: str, timeout_s: float = 12.0) -> None:
        sel_js = json.dumps(host_selector)
        self.wait_for(
            f"""(() => {{
                const host = document.querySelector({sel_js});
                return Boolean(host && host.querySelector("svg.main-svg") && host._fullLayout && Array.isArray(host.data) && host.data.length > 0);
            }})()""",
            timeout_s=timeout_s,
            desc=f"Plotly mounted on {host_selector}",
        )

    def get_plotly_state(self, host_selector: str) -> Dict[str, Any]:
        sel_js = json.dumps(host_selector)
        return self.eval_js(
            f"""(() => {{
                const host = document.querySelector({sel_js});
                if (!host || !host._fullLayout) return null;
                const fl = host._fullLayout;
                const hr = host.getBoundingClientRect();
                const annotationOutliers = [];
                for (const ann of host.querySelectorAll("svg.main-svg g.annotation")) {{
                    const ar = ann.getBoundingClientRect();
                    if (ar.width > 0 && (ar.left < hr.left - 4 || ar.right > hr.right + 4)) {{
                        annotationOutliers.push({{ text: ann.textContent, left: ar.left, right: ar.right, hostLeft: hr.left, hostRight: hr.right }});
                    }}
                }}
                return {{
                    yaxisType: fl.yaxis ? fl.yaxis.type : null,
                    yaxisTickText: fl.yaxis && fl.yaxis.ticktext ? fl.yaxis.ticktext : null,
                    xaxisRange: fl.xaxis ? fl.xaxis.range : null,
                    traceCount: Array.isArray(host.data) ? host.data.length : 0,
                    traceNames: Array.isArray(host.data) ? host.data.map(t => t.name || t.type || "") : [],
                    traceY0: Array.isArray(host.data) ? host.data.map(t => (Array.isArray(t.y) ? t.y[0] : null)) : [],
                    traceYLast: Array.isArray(host.data) ? host.data.map(t => (Array.isArray(t.y) && t.y.length ? t.y[t.y.length - 1] : null)) : [],
                    annotationOutliers,
                }};
            }})()"""
        )

    def trigger_plotly_zoom(self, host_selector: str, start_date: str, end_date: str) -> List[Dict[str, Any]]:
        self.wait_for_plotly_mounted(host_selector)
        before_count = len(self.get_fetch_log())
        sel_js = json.dumps(host_selector)
        self.eval_js(
            f"""window.Plotly.relayout(document.querySelector({sel_js}), {{
                "xaxis.range[0]": {json.dumps(start_date)},
                "xaxis.range[1]": {json.dumps(end_date)}
            }})""",
            await_promise=True,
        )
        self.wait_for(
            f"(window.__wcFetchHistory || []).slice({before_count}).some(f => f.url.includes('/api/portfolio/backtest'))",
            timeout_s=10.0,
            desc="debounced /api/portfolio/backtest after zoom",
        )
        self.wait_idle()
        return self.get_fetch_log()[before_count:]
