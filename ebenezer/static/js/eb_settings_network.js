/**
 * Ebenezer Money Settings Network Access, Passcode, Diagnostic Log & Server Control (`eb_settings_network.js`).
 *
 * Manages desktop network binding preferences (`loopback`, `tailscale`, `lan` in `0o600`
 * `network_config.json`), restart-required badge, loopback-only Restart/Stop Server controls,
 * loopback diagnostic log path/viewer/downloader, copyable Tailscale / LAN URLs, and 1-click
 * Reveal, Save, Copy, and Regenerate passcode controls. Zero raw hex or hardcoded rgba literals.
 */
(function () {
  "use strict";

  const WC = window.WC;
  if (!WC || !WC.api || !WC.ui) {
    throw new Error("eb_core.js must load before eb_settings_network.js");
  }

  const BIND_MODE_LABELS = { loopback: "Local only", tailscale: "Tailscale VPN", lan: "Local Wi-Fi / LAN", custom: "Custom host" };
  const MASKED_PASSCODE = "••••-••••-••••";
  const MIN_CUSTOM_PASSCODE_LEN = 8;
  const DEFAULT_RESTART_TEXT = "Restart Ebenezer Money to apply new network binding";
  const RESTART_POLL_INITIAL_MS = 400;
  const RESTART_POLL_INTERVAL_MS = 250;
  const RESTART_POLL_TIMEOUT_MS = 15000;

  let NETWORK_STATUS = null;
  let REVEALED_PASSCODE = "";
  let IS_PASSCODE_REVEALED = false;
  let HAS_UNSAVED_DRAFT = false;
  let DRAFT_PASSCODE = "";
  let STATUS_CLEAR_TIMER = null;
  let SERVER_STOPPED = false;
  const BUTTON_RESET_TIMERS = new Map();

  const sleepMs = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const trackDocPromise = (promise) => {
    if (typeof document !== "undefined" && typeof document._trackAsync === "function") document._trackAsync(promise);
    return promise;
  };

  async function copyTextWithFallback(rawText) {
    const text = String(rawText || "");
    if (!text) return false;
    if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try { await navigator.clipboard.writeText(text); return true; } catch (_) {}
    }
    if (typeof document === "undefined" || !document.body || typeof document.createElement !== "function") return false;
    const helper = document.createElement("textarea");
    helper.value = text;
    helper.setAttribute("readonly", "");
    helper.className = "sr-only";
    document.body.appendChild(helper);
    try {
      helper.focus();
      if (typeof helper.select === "function") helper.select();
      return typeof document.execCommand === "function" ? Boolean(document.execCommand("copy")) : false;
    } catch (_) {
      return false;
    } finally {
      if (helper.parentNode) helper.parentNode.removeChild(helper);
    }
  }

  function flashButtonLabel(btnEl, tempLabel, restoreLabel) {
    if (!btnEl) return;
    const prevTimer = BUTTON_RESET_TIMERS.get(btnEl);
    if (prevTimer) clearTimeout(prevTimer);
    btnEl.textContent = tempLabel;
    BUTTON_RESET_TIMERS.set(btnEl, setTimeout(() => { btnEl.textContent = restoreLabel; BUTTON_RESET_TIMERS.delete(btnEl); }, 1800));
  }

  function setStatusText(elId, message, isError = false, autoClearMs = 0) {
    const statusEl = document.getElementById(elId);
    if (!statusEl) return;
    if (autoClearMs > 0 && STATUS_CLEAR_TIMER) { clearTimeout(STATUS_CLEAR_TIMER); STATUS_CLEAR_TIMER = null; }
    const clean = String(message || "").trim();
    statusEl.textContent = clean;
    statusEl.hidden = !clean;
    if (statusEl.classList) statusEl.classList.toggle("is-error", Boolean(clean && isError));
    if (clean && autoClearMs > 0) {
      STATUS_CLEAR_TIMER = setTimeout(() => {
        statusEl.textContent = ""; statusEl.hidden = true;
        if (statusEl.classList) statusEl.classList.remove("is-error");
        STATUS_CLEAR_TIMER = null;
      }, autoClearMs);
    }
  }

  const setNetworkFeedback = (msg, isErr = false) => setStatusText("network-passcode-status", msg, isErr, 5000);
  const setServerControlStatus = (msg, isErr = false) => setStatusText("server-control-status", msg, isErr, 0);

  function syncPasscodeDisplay() {
    const dispEl = document.getElementById("network-passcode-display");
    const revealBtn = document.getElementById("btn-network-passcode-reveal");
    if (!dispEl) return;
    if (HAS_UNSAVED_DRAFT) {
      dispEl.type = IS_PASSCODE_REVEALED ? "text" : "password";
      dispEl.value = DRAFT_PASSCODE;
    } else if (IS_PASSCODE_REVEALED && REVEALED_PASSCODE) {
      dispEl.type = "text";
      dispEl.value = REVEALED_PASSCODE;
    } else {
      dispEl.type = "password";
      dispEl.value = (NETWORK_STATUS && NETWORK_STATUS.passcode_masked) || MASKED_PASSCODE;
    }
    if (revealBtn) {
      revealBtn.textContent = IS_PASSCODE_REVEALED ? "Hide" : "Reveal";
      revealBtn.setAttribute("aria-pressed", IS_PASSCODE_REVEALED ? "true" : "false");
    }
  }

  function renderServerControlState(status) {
    const restartBtn = document.getElementById("btn-server-restart");
    const stopBtn = document.getElementById("btn-server-stop");
    const hintEl = document.getElementById("server-control-hint");
    const logPathInput = document.getElementById("diagnostic-log-path-display");
    const copyLogPathBtn = document.getElementById("btn-copy-log-path");
    const viewLogBtn = document.getElementById("btn-view-diagnostic-log");
    const downloadLogBtn = document.getElementById("btn-download-diagnostic-log");

    const isStatic = Boolean(WC.isStaticDemo && WC.isStaticDemo());
    const ctrl = (status && typeof status.server_control === "object" && status.server_control) || null;
    if (restartBtn) restartBtn.disabled = !Boolean(!SERVER_STOPPED && !isStatic && ctrl && ctrl.can_restart);
    if (stopBtn) stopBtn.disabled = !Boolean(!SERVER_STOPPED && !isStatic && ctrl && ctrl.can_stop);

    const resolvedLogPath = String((ctrl && ctrl.diagnostic_log_path) || "").trim();
    const canViewLogs = Boolean(!SERVER_STOPPED && !isStatic && ctrl && ctrl.can_view_logs);
    if (logPathInput) {
      logPathInput.value = isStatic
        ? "~/.ebenezer/logs/ebenezer.log (local install path)"
        : resolvedLogPath || "Available only on host computer (127.0.0.1)";
    }
    if (copyLogPathBtn) copyLogPathBtn.disabled = !Boolean(!isStatic && resolvedLogPath);
    if (viewLogBtn) viewLogBtn.disabled = !canViewLogs;
    if (downloadLogBtn) downloadLogBtn.disabled = !canViewLogs;

    if (!hintEl) return;
    if (SERVER_STOPPED) {
      hintEl.textContent = "Server stopped. Relaunch Ebenezer Money from Applications, Desktop, or Start Menu to reconnect.";
    } else if (isStatic) {
      hintEl.textContent = "Server controls are disabled in the static web demo.";
    } else if (ctrl && !ctrl.managed_by_desktop) {
      hintEl.textContent = "Managed externally (Docker or custom uvicorn); restart or stop from your container or terminal.";
    } else if (ctrl && !ctrl.is_local_request) {
      hintEl.textContent = "Use Restart Server to load updates or network changes remotely; Stop Server is allowed only on the host computer (127.0.0.1).";
    } else {
      hintEl.textContent = "Use Restart Server to reload edited Python code or apply a new network binding, or Stop Server to shut down cleanly.";
    }
    if (isStatic) WC.ui.applyStaticDemoSettingsLock?.();
  }

  async function waitForServerRestart(previousBootId) {
    await sleepMs(RESTART_POLL_INITIAL_MS);
    const deadline = Date.now() + RESTART_POLL_TIMEOUT_MS;
    while (Date.now() < deadline) {
      try {
        const resp = await fetch("/api/state/revision", {
          method: "GET", credentials: "same-origin", cache: "no-store", headers: { Accept: "application/json" },
        });
        if (resp.status === 401) return true;
        if (resp.ok) {
          const data = await resp.json();
          const bootId = String((data && data.server_boot_id) || "").trim();
          if (!previousBootId || (bootId && bootId !== previousBootId)) return true;
        }
      } catch (_) {}
      await sleepMs(RESTART_POLL_INTERVAL_MS);
    }
    return false;
  }

  async function handleRestartServerClick() {
    const isRemote = Boolean(NETWORK_STATUS?.server_control && !NETWORK_STATUS.server_control.is_local_request);
    const pendingMode = String(document.getElementById("network-bind-mode-select")?.value || NETWORK_STATUS?.bind_mode || "");
    const msg = isRemote && pendingMode === "loopback"
      ? "Network binding is set to Local only (127.0.0.1). Restarting now will disconnect this remote session until Tailscale or LAN access is re-enabled on the host computer. Restart anyway?"
      : "This cleanly restarts the Python server to load updated code or apply a new network binding. Your SQLite data is preserved and this page will reload automatically once ready.";
    if (!(await WC.ui.confirmDestructiveAction({ title: "Restart Ebenezer Money server?", message: msg, confirmLabel: "Restart Server" }))) return;

    const prevBoot = String(NETWORK_STATUS?.server_control?.server_boot_id || "");
    await WC.ui.withGlobalBusy("Restarting Ebenezer Money server…", async () => {
      const res = await WC.api.fetchJson("/api/server/restart", { method: "POST" });
      setServerControlStatus("Restarting Ebenezer Money server…", false);
      if (await waitForServerRestart(String((res && res.previous_boot_id) || prevBoot))) {
        window.location?.reload?.();
        return;
      }
      setServerControlStatus("Ebenezer Money did not finish restarting within 15 seconds. Check logs/launcher-stderr.log or run .venv/bin/python -m ebenezer on the host.", true);
    });
  }

  async function handleStopServerClick() {
    const confirmed = await WC.ui.confirmDestructiveAction({
      title: "Stop Ebenezer Money server?",
      message:
        "This cleanly shuts down the local Ebenezer Money server. Your SQLite data is already saved. Relaunch Ebenezer Money from Applications, Desktop, or Start Menu whenever you want to open it again.",
      confirmLabel: "Stop Server",
    });
    if (!confirmed) return;

    await WC.api.fetchJson("/api/server/stop", { method: "POST" });
    SERVER_STOPPED = true;
    if (typeof WC.ui.stopMultiClientRevisionWatcher === "function") WC.ui.stopMultiClientRevisionWatcher();
    renderServerControlState(NETWORK_STATUS);
    setServerControlStatus(
      "Ebenezer Money server stopped. You can close this tab or relaunch from Applications, Desktop, or Start Menu.",
      false
    );
  }

  function renderNetworkAccessStatus(status) {
    if (!status || typeof status !== "object") return;
    NETWORK_STATUS = status;

    const modeSelect = document.getElementById("network-bind-mode-select");
    if (modeSelect && status.bind_mode) modeSelect.value = String(status.bind_mode);

    const activeBadge = document.getElementById("network-active-listener-badge");
    if (activeBadge) {
      const host = String(status.active_bind_host || "127.0.0.1");
      const port = Number(status.active_port || 8080);
      const modeLabel = BIND_MODE_LABELS[String(status.active_bind_mode || "loopback")] || BIND_MODE_LABELS.custom;
      activeBadge.textContent = `Active listener: ${host}:${port} (${modeLabel})`;
    }

    const restartBadge = document.getElementById("network-restart-badge");
    if (restartBadge) {
      const needsRestart = Boolean(status.restart_required);
      restartBadge.hidden = !needsRestart;
      restartBadge.textContent = needsRestart ? String(status.restart_badge_text || DEFAULT_RESTART_TEXT) : "";
    }

    for (const [inputId, btnId, field] of [
      ["network-tailscale-url-display", "btn-copy-tailscale-url", "tailscale_url"],
      ["network-lan-url-display", "btn-copy-lan-url", "lan_url"],
    ]) {
      const inp = document.getElementById(inputId);
      const btn = document.getElementById(btnId);
      const url = status[field] ? String(status[field]) : "";
      if (inp) inp.value = url || "Not detected on this computer";
      if (btn) btn.disabled = !url || Boolean(WC.isStaticDemo?.());
    }

    if (!HAS_UNSAVED_DRAFT) syncPasscodeDisplay();
    renderServerControlState(status);
    WC.ui.renderSettingsMcpConnect?.(status);
    if (WC.isStaticDemo?.()) WC.ui.applyStaticDemoSettingsLock?.();
  }
  async function fetchPlaintextPasscode() {
    if (REVEALED_PASSCODE) return REVEALED_PASSCODE;
    const data = await WC.api.fetchJson("/api/network-access/passcode");
    const code = String((data && data.passcode) || "").trim();
    if (!code) throw new Error("Local access passcode response was empty.");
    REVEALED_PASSCODE = code;
    return REVEALED_PASSCODE;
  }

  function refreshSettingsNetworkAccess() {
    return trackDocPromise((async () => {
      try { const status = await WC.api.fetchJson("/api/network-access"); renderNetworkAccessStatus(status); return status; }
      catch (err) { setNetworkFeedback(err?.message || "Could not load network access status.", true); return null; }
    })());
  }

  async function saveCustomPasscode() {
    const dispEl = document.getElementById("network-passcode-display");
    const saveBtn = document.getElementById("btn-network-passcode-save");
    const rawCandidate = HAS_UNSAVED_DRAFT ? DRAFT_PASSCODE : IS_PASSCODE_REVEALED && dispEl ? dispEl.value : "";
    const clean = String(rawCandidate || "").trim();
    if (!clean || clean === MASKED_PASSCODE) {
      setNetworkFeedback("Type your own passcode (8+ characters) before clicking Save.", true);
      dispEl?.focus();
      return;
    }
    if (clean.length < MIN_CUSTOM_PASSCODE_LEN) {
      setNetworkFeedback(`Passcode must be at least ${MIN_CUSTOM_PASSCODE_LEN} characters.`, true);
      dispEl?.focus();
      return;
    }
    const res = await WC.api.fetchJson("/api/network-access/passcode", {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ passcode: clean }),
    });
    REVEALED_PASSCODE = String((res && res.passcode) || clean).trim();
    HAS_UNSAVED_DRAFT = false;
    DRAFT_PASSCODE = "";
    syncPasscodeDisplay();
    flashButtonLabel(saveBtn, "Saved", "Save");
    setNetworkFeedback("Saved custom access passcode and signed out any connected non-local devices.");
  }

  function wireCopyUrlButton(btnId, field, label) {
    const btn = document.getElementById(btnId);
    if (!btn) return;
    btn.addEventListener("click", WC.ui.runUiAsync(async () => {
      const url = String((NETWORK_STATUS && NETWORK_STATUS[field]) || "").trim();
      if (!url) return;
      if (await copyTextWithFallback(url)) {
        flashButtonLabel(btn, "Copied", "Copy URL");
        setNetworkFeedback(`${label} copied to clipboard.`);
      }
    }));
  }

  function initSettingsNetworkAccess() {
    const modeSelect = document.getElementById("network-bind-mode-select");
    const dispEl = document.getElementById("network-passcode-display");
    const revealBtn = document.getElementById("btn-network-passcode-reveal");
    const saveBtn = document.getElementById("btn-network-passcode-save");
    const copyPassBtn = document.getElementById("btn-network-passcode-copy");
    const regenBtn = document.getElementById("btn-network-passcode-regenerate");
    const copyLogPathBtn = document.getElementById("btn-copy-log-path");
    const viewLogBtn = document.getElementById("btn-view-diagnostic-log");
    const downloadLogBtn = document.getElementById("btn-download-diagnostic-log");

    const bindServerBtn = (id, handler, fallbackErr) => {
      const btn = document.getElementById(id);
      if (!btn) return;
      btn.addEventListener("click", WC.ui.runUiAsync(async () => {
        try { await handler(); } catch (err) { setServerControlStatus(err?.message || fallbackErr, true); }
      }));
    };
    bindServerBtn("btn-server-restart", handleRestartServerClick, "Could not restart Ebenezer Money server.");
    bindServerBtn("btn-server-stop", handleStopServerClick, "Could not stop Ebenezer Money server.");

    if (copyLogPathBtn) {
      copyLogPathBtn.addEventListener("click", WC.ui.runUiAsync(async () => {
        const pathText = String(NETWORK_STATUS?.server_control?.diagnostic_log_path || "").trim();
        if (pathText && (await copyTextWithFallback(pathText))) {
          flashButtonLabel(copyLogPathBtn, "Copied", "Copy Path");
          setServerControlStatus("Diagnostic log path copied to clipboard.", false);
        }
      }));
    }
    if (viewLogBtn) {
      viewLogBtn.addEventListener("click", WC.ui.runUiAsync(async () => {
        const viewerEl = document.getElementById("diagnostic-log-viewer");
        if (!viewerEl) return;
        if (!viewerEl.hidden) {
          viewerEl.hidden = true;
          viewLogBtn.setAttribute("aria-expanded", "false");
          viewLogBtn.textContent = "View Log";
          return;
        }
        const data = await WC.api.fetchJson("/api/diagnostics/log?lines=120");
        viewerEl.textContent = String((data && data.content) || "No diagnostic log entries recorded yet.");
        viewerEl.hidden = false;
        viewLogBtn.setAttribute("aria-expanded", "true");
        viewLogBtn.textContent = "Hide Log";
      }));
    }
    if (downloadLogBtn) {
      downloadLogBtn.addEventListener("click", WC.ui.runUiAsync(async () => {
        const data = await WC.api.fetchJson("/api/diagnostics/log?lines=500");
        const logText = String((data && data.content) || "") + "\n";
        if (typeof document !== "undefined" && typeof Blob === "function" && typeof URL?.createObjectURL === "function") {
          const url = URL.createObjectURL(new Blob([logText], { type: "text/plain;charset=utf-8" }));
          const a = document.createElement("a");
          a.href = url;
          a.download = "ebenezer-diagnostic.log";
          document.body.appendChild(a);
          a.click();
          a.remove();
          URL.revokeObjectURL(url);
        }
        flashButtonLabel(downloadLogBtn, "Downloaded", "Download");
        setServerControlStatus("Downloaded ebenezer-diagnostic.log.", false);
      }));
    }

    if (dispEl) {
      dispEl.addEventListener("focus", () => {
        if (!IS_PASSCODE_REVEALED && !HAS_UNSAVED_DRAFT && dispEl.value === MASKED_PASSCODE) dispEl.value = "";
      });
      dispEl.addEventListener("blur", () => {
        if (!IS_PASSCODE_REVEALED && !HAS_UNSAVED_DRAFT && dispEl.value === "") dispEl.value = MASKED_PASSCODE;
      });
      dispEl.addEventListener("input", () => {
        const val = String(dispEl.value || "");
        HAS_UNSAVED_DRAFT = !(!IS_PASSCODE_REVEALED && val === "");
        DRAFT_PASSCODE = HAS_UNSAVED_DRAFT ? val : "";
      });
      dispEl.addEventListener("keydown", WC.ui.runUiAsync(async (ev) => {
        if (ev.key === "Enter") { ev.preventDefault(); await saveCustomPasscode(); }
      }));
    }

    if (modeSelect) {
      modeSelect.addEventListener("change", WC.ui.runUiAsync(async () => {
        const updated = await WC.api.fetchJson("/api/network-access", {
          method: "PUT", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ bind_mode: String(modeSelect.value || "loopback").trim() }),
        });
        renderNetworkAccessStatus(updated);
        setNetworkFeedback(updated?.restart_required ? DEFAULT_RESTART_TEXT : "Network binding matches the active listener.");
      }));
    }

    if (revealBtn) {
      revealBtn.addEventListener("click", WC.ui.runUiAsync(async () => {
        if (HAS_UNSAVED_DRAFT || IS_PASSCODE_REVEALED) {
          IS_PASSCODE_REVEALED = !IS_PASSCODE_REVEALED;
          syncPasscodeDisplay();
          return;
        }
        await fetchPlaintextPasscode();
        IS_PASSCODE_REVEALED = true;
        syncPasscodeDisplay();
      }));
    }
    if (saveBtn) saveBtn.addEventListener("click", WC.ui.runUiAsync(saveCustomPasscode));
    if (copyPassBtn) {
      copyPassBtn.addEventListener("click", WC.ui.runUiAsync(async () => {
        const code = HAS_UNSAVED_DRAFT && DRAFT_PASSCODE.trim() ? DRAFT_PASSCODE.trim() : await fetchPlaintextPasscode();
        if (await copyTextWithFallback(code)) {
          flashButtonLabel(copyPassBtn, "Copied", "Copy");
          setNetworkFeedback("Passcode copied to clipboard.");
        } else {
          IS_PASSCODE_REVEALED = true;
          syncPasscodeDisplay();
          setNetworkFeedback("Clipboard unavailable; revealed passcode so you can copy it manually.");
        }
      }));
    }
    if (regenBtn) {
      regenBtn.addEventListener("click", WC.ui.runUiAsync(async () => {
        const res = await WC.api.fetchJson("/api/network-access/passcode/regenerate", { method: "POST" });
        const nextCode = String((res && res.passcode) || "").trim();
        if (nextCode) {
          HAS_UNSAVED_DRAFT = false; DRAFT_PASSCODE = ""; REVEALED_PASSCODE = nextCode; IS_PASSCODE_REVEALED = true;
          syncPasscodeDisplay();
          setNetworkFeedback("Generated a new random passcode and signed out any connected non-local devices.");
        }
      }));
    }

    wireCopyUrlButton("btn-copy-tailscale-url", "tailscale_url", "Tailscale URL");
    wireCopyUrlButton("btn-copy-lan-url", "lan_url", "Local Wi-Fi / LAN URL");
    if (WC.isStaticDemo?.()) WC.ui.applyStaticDemoSettingsLock?.();
  }

  WC.ui.copyTextWithFallback = copyTextWithFallback;
  WC.ui.refreshSettingsNetworkAccess = refreshSettingsNetworkAccess;
  WC.registerCoreInit(initSettingsNetworkAccess);
})();
