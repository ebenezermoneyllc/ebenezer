/**
 * Ebenezer Money Settings 1-Click Local MCP Client Setup (`settings/settings_mcp_connect.js`).
 *
 * Renders loopback-only MCP launch configs for Claude Desktop, Claude Code CLI, Cursor/Windsurf,
 * and Generic MCP JSON across `.venv`, `docker exec -i`, and standalone `docker run -i --rm`,
 * with `--mcp-redact-details` enabled by default. Hidden on non-local and static demo sessions.
 * Zero raw hex or hardcoded rgba literals; uses `textContent` / safe DOM methods only.
 */
(function () {
  "use strict";

  const WC = window.WC;
  if (!WC || !WC.ui) {
    throw new Error("eb_core.js must load before settings/settings_mcp_connect.js");
  }

  const CLIENT_CONFIG_HINTS = {
    claude_desktop:
      "Paste into ~/Library/Application Support/Claude/claude_desktop_config.json (macOS) or %APPDATA%\\Claude\\claude_desktop_config.json (Windows).",
    claude_code: "Run in your terminal to add Ebenezer Money to Claude Code.",
    cursor_windsurf: "Paste into ~/.cursor/mcp.json (or .cursor/mcp.json) or Windsurf mcp_config.json.",
    generic_mcp: "Paste into any local MCP client supporting stdio JSON-RPC 2.0.",
  };

  let CURRENT_MCP_SETUP = null;
  let INITIALIZED_REDACT_DEFAULT = false;
  let USER_TOGGLED_REDACT = false;
  const BUTTON_RESET_TIMERS = new Map();

  async function copyTextWithFallback(rawText) {
    const text = String(rawText || "");
    if (!text) return false;
    if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_) {}
    }
    if (typeof document === "undefined" || !document.body || typeof document.createElement !== "function") {
      return false;
    }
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
    BUTTON_RESET_TIMERS.set(
      btnEl,
      setTimeout(() => {
        btnEl.textContent = restoreLabel;
        BUTTON_RESET_TIMERS.delete(btnEl);
      }, 1800)
    );
  }

  function quoteShellToken(rawToken) {
    const token = String(rawToken || "");
    if (/^[A-Za-z0-9_./:=,@+-]+$/.test(token)) return token;
    return `"${token.replace(/(["\\$`])/g, "\\$1")}"`;
  }

  function resolveLaunchCommandAndArgs(mcpSetup, launchMode, redactDetails) {
    const serverName = String(mcpSetup?.server_name || "ebenezer-money").trim() || "ebenezer-money";
    const redactFlag = String(mcpSetup?.redact_flag || "--mcp-redact-details").trim() || "--mcp-redact-details";
    const modeSpec =
      mcpSetup?.launch_modes && typeof mcpSetup.launch_modes === "object"
        ? mcpSetup.launch_modes[launchMode]
        : null;

    let command = "";
    let args = [];
    if (modeSpec && modeSpec.command && Array.isArray(modeSpec.args)) {
      command = String(modeSpec.command);
      args = modeSpec.args.map((a) => String(a));
    } else if (launchMode === "docker_exec") {
      const containerName = String(mcpSetup?.docker_container_name || "ebenezer").trim() || "ebenezer";
      command = "docker";
      args = ["exec", "-i", containerName, "python", "-m", "ebenezer", "--mcp"];
    } else if (launchMode === "docker_run_standalone") {
      const volSpec = String(mcpSetup?.docker_volume || "ebenezer_data:/data").trim() || "ebenezer_data:/data";
      const imageRef =
        String(mcpSetup?.docker_image || "").trim() ||
        `ghcr.io/ebenezermoneyllc/ebenezer:${String(WC.state?.runtimeConfig?.app_version || "0.12.0")}`;
      command = "docker";
      args = ["run", "-i", "--rm", "-v", volSpec, imageRef, "python", "-m", "ebenezer", "--mcp"];
    } else {
      command = String(mcpSetup?.python_command || "python3").trim() || "python3";
      args = mcpSetup?.is_frozen ? ["--mcp"] : ["-m", "ebenezer", "--mcp"];
    }

    if (redactDetails && !args.includes(redactFlag)) {
      args.push(redactFlag);
    } else if (!redactDetails) {
      args = args.filter((a) => a !== redactFlag);
    }
    return { serverName, command, args };
  }

  function buildClientSnippet(mcpSetup, clientKey, launchMode, redactDetails) {
    const { serverName, command, args } = resolveLaunchCommandAndArgs(mcpSetup, launchMode, redactDetails);
    if (clientKey === "claude_code") {
      const fullCmd = [command, ...args].map(quoteShellToken).join(" ");
      return `claude mcp add --transport stdio --scope user ${quoteShellToken(serverName)} -- ${fullCmd}`;
    }
    return JSON.stringify(
      {
        mcpServers: {
          [serverName]: {
            command,
            args,
          },
        },
      },
      null,
      2
    );
  }

  function renderMcpSnippetDom() {
    const accordion = document.getElementById("settings-mcp-connect-accordion");
    const clientSel = document.getElementById("mcp-connect-client-select");
    const launchSel = document.getElementById("mcp-connect-launch-select");
    const redactChk = document.getElementById("mcp-connect-redact-checkbox");
    const codeEl = document.getElementById("mcp-connect-snippet-code");
    const hintEl = document.getElementById("mcp-connect-path-hint");
    const badgeEl = document.getElementById("mcp-connect-mode-badge");
    if (!accordion || !CURRENT_MCP_SETUP) return;

    const clientKey = String(clientSel?.value || "claude_desktop").trim();
    const launchMode = String(launchSel?.value || "local_venv").trim();
    const redactDetails = redactChk ? Boolean(redactChk.checked) : true;

    if (codeEl) {
      codeEl.textContent = buildClientSnippet(CURRENT_MCP_SETUP, clientKey, launchMode, redactDetails);
    }
    if (hintEl) {
      hintEl.textContent = CLIENT_CONFIG_HINTS[clientKey] || CLIENT_CONFIG_HINTS.generic_mcp;
    }
    if (badgeEl) {
      badgeEl.textContent = redactDetails ? "Read-only · Masked PII" : "Read-only · Full details";
    }
  }

  function renderSettingsMcpConnect(status) {
    const accordion = document.getElementById("settings-mcp-connect-accordion");
    if (!accordion) return;
    const isStatic = Boolean(WC.isStaticDemo && WC.isStaticDemo());
    const ctrl = status && typeof status.server_control === "object" ? status.server_control : null;
    const mcpSetup = ctrl && typeof ctrl.mcp_setup === "object" && ctrl.mcp_setup ? ctrl.mcp_setup : null;
    const isLocal = Boolean(ctrl && ctrl.is_local_request !== false);

    if (isStatic || !isLocal || !mcpSetup) {
      CURRENT_MCP_SETUP = null;
      accordion.hidden = true;
      return;
    }

    CURRENT_MCP_SETUP = mcpSetup;
    accordion.hidden = false;
    const redactChk = document.getElementById("mcp-connect-redact-checkbox");
    if (redactChk && !USER_TOGGLED_REDACT && !INITIALIZED_REDACT_DEFAULT) {
      redactChk.checked = mcpSetup.default_redact_details !== false;
      INITIALIZED_REDACT_DEFAULT = true;
    }
    renderMcpSnippetDom();
  }

  function initSettingsMcpConnect() {
    const accordion = document.getElementById("settings-mcp-connect-accordion");
    if (!accordion) return;
    if (WC.isStaticDemo && WC.isStaticDemo()) {
      accordion.hidden = true;
      return;
    }

    const clientSel = document.getElementById("mcp-connect-client-select");
    const launchSel = document.getElementById("mcp-connect-launch-select");
    const redactChk = document.getElementById("mcp-connect-redact-checkbox");
    const copyBtn = document.getElementById("btn-mcp-connect-copy");
    const codeEl = document.getElementById("mcp-connect-snippet-code");
    const hintEl = document.getElementById("mcp-connect-path-hint");

    clientSel?.addEventListener("change", renderMcpSnippetDom);
    launchSel?.addEventListener("change", renderMcpSnippetDom);
    redactChk?.addEventListener("change", () => {
      USER_TOGGLED_REDACT = true;
      renderMcpSnippetDom();
    });

    if (copyBtn) {
      copyBtn.addEventListener(
        "click",
        WC.ui.runUiAsync(async () => {
          const text = String(codeEl?.textContent || "").trim();
          if (!text) return;
          const copied = await copyTextWithFallback(text);
          if (copied) {
            flashButtonLabel(copyBtn, "Copied", "Copy config");
            const clientKey = String(clientSel?.value || "claude_desktop").trim();
            if (hintEl) {
              hintEl.textContent = CLIENT_CONFIG_HINTS[clientKey] || CLIENT_CONFIG_HINTS.generic_mcp;
            }
          } else if (hintEl) {
            hintEl.textContent = "Clipboard unavailable — select and copy the config snippet above.";
          }
        })
      );
    }
  }

  WC.ui.renderSettingsMcpConnect = renderSettingsMcpConnect;
  WC.registerCoreInit(initSettingsMcpConnect);
})();
