import readline from "node:readline";

const wsUrl = process.argv[2];
if (!wsUrl) {
  console.error("Usage: node _cdp_driver.mjs <wsUrl>");
  process.exit(2);
}

const ws = new WebSocket(wsUrl);
let seq = 1;
const pending = new Map();
const capturedErrors = [];
const reqMeta = new Map();
const eventWaiters = new Map();

function pushEventWaiter(methodName, fn) {
  if (!eventWaiters.has(methodName)) {
    eventWaiters.set(methodName, []);
  }
  eventWaiters.get(methodName).push(fn);
}

function removeEventWaiter(methodName, fn) {
  const arr = eventWaiters.get(methodName);
  if (!arr || arr.length === 0) return;
  eventWaiters.set(methodName, arr.filter((x) => x !== fn));
}

function resolveEventWaiters(methodName, params) {
  const arr = eventWaiters.get(methodName);
  if (!arr || arr.length === 0) return;
  const remaining = [];
  for (const fn of arr) {
    if (!fn(params)) {
      remaining.push(fn);
    }
  }
  eventWaiters.set(methodName, remaining);
}

function cdpSend(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = seq++;
    const timer = setTimeout(() => {
      if (pending.has(id)) {
        pending.delete(id);
        reject(new Error(`CDP timeout calling ${method}`));
      }
    }, 70000);
    pending.set(id, {
      resolve: (val) => {
        clearTimeout(timer);
        resolve(val);
      },
      reject: (err) => {
        clearTimeout(timer);
        reject(err);
      },
    });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

ws.addEventListener("message", (ev) => {
  let msg;
  try {
    msg = JSON.parse(String(ev.data));
  } catch {
    return;
  }

  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) {
      reject(new Error(`CDP error ${msg.error.code}: ${msg.error.message}`));
    } else {
      resolve(msg.result);
    }
    return;
  }

  if (msg.method) {
    const p = msg.params || {};
    resolveEventWaiters(msg.method, p);

    if (msg.method === "Runtime.exceptionThrown") {
      const det = p.exceptionDetails || {};
      const ex = det.exception || {};
      const desc = ex.description || ex.value || det.text || JSON.stringify(det);
      capturedErrors.push({
        kind: "exception",
        text: String(desc),
        url: det.url || "",
        line: det.lineNumber ?? null,
      });
    } else if (msg.method === "Runtime.consoleAPICalled") {
      const ctype = String(p.type || "");
      if (ctype === "error" || ctype === "assert") {
        const parts = (p.args || []).map((a) =>
          a.value !== undefined ? String(a.value) : a.description || a.type || ""
        );
        capturedErrors.push({
          kind: "console_error",
          type: ctype,
          text: parts.join(" ").trim() || `console.${ctype}`,
        });
      }
    } else if (msg.method === "Network.requestWillBeSent") {
      if (p.requestId && p.request) {
        reqMeta.set(p.requestId, {
          url: String(p.request.url || ""),
          method: String(p.request.method || "GET"),
        });
      }
    } else if (msg.method === "Network.responseReceived") {
      const resp = p.response || {};
      const status = Number(resp.status || 0);
      if (status >= 400) {
        const meta = reqMeta.get(p.requestId) || {};
        capturedErrors.push({
          kind: "http_error",
          status,
          url: String(resp.url || meta.url || ""),
          method: String(meta.method || "GET"),
        });
      }
    } else if (msg.method === "Network.loadingFailed") {
      const meta = reqMeta.get(p.requestId) || {};
      const url = String(meta.url || "");
      const canceled = Boolean(p.canceled);
      const isSse = url.includes("/api/events/stream");
      if (!canceled && !isSse) {
        capturedErrors.push({
          kind: "network_failed",
          errorText: String(p.errorText || "loadingFailed"),
          url,
        });
      }
    } else if (msg.method === "Log.entryAdded") {
      const entry = p.entry || {};
      const level = String(entry.level || "").toLowerCase();
      const source = String(entry.source || "").toLowerCase();
      const text = String(entry.text || "");
      if (source === "security" || (level === "error" && /content security policy/i.test(text))) {
        capturedErrors.push({
          kind: "csp_violation",
          source,
          level,
          text,
          url: String(entry.url || ""),
        });
      }
    }
  }
});

const FETCH_HOOK_JS = `(() => {
  if (window.__wcFetchHookInstalled) return;
  window.__wcFetchHookInstalled = true;
  window.__wcInFlightFetches = 0;
  window.__wcFetchHistory = [];
  window.__wcCspViolations = [];
  document.addEventListener("securitypolicyviolation", (ev) => {
    window.__wcCspViolations.push({
      blockedURI: String(ev.blockedURI || ""),
      violatedDirective: String(ev.violatedDirective || ""),
      effectiveDirective: String(ev.effectiveDirective || ""),
      sourceFile: String(ev.sourceFile || ""),
      lineNumber: ev.lineNumber ?? null,
    });
  });
  const origFetch = window.fetch;
  if (typeof origFetch === "function") {
    window.fetch = function(input, init) {
      const url = typeof input === "string" ? input : (input && input.url) || String(input);
      const method = (init && init.method) || (input && input.method) || "GET";
      window.__wcInFlightFetches += 1;
      const startedAt = Date.now();
      return origFetch.apply(this, arguments).then(
        (resp) => {
          window.__wcInFlightFetches = Math.max(0, window.__wcInFlightFetches - 1);
          window.__wcFetchHistory.push({ url, method, status: resp.status, ts: startedAt });
          if (window.__wcFetchHistory.length > 200) window.__wcFetchHistory.shift();
          return resp;
        },
        (err) => {
          window.__wcInFlightFetches = Math.max(0, window.__wcInFlightFetches - 1);
          window.__wcFetchHistory.push({ url, method, status: -1, error: String(err), ts: startedAt });
          if (window.__wcFetchHistory.length > 200) window.__wcFetchHistory.shift();
          throw err;
        }
      );
    };
  }
})();`;

async function evalJs(expression, awaitPromise = false) {
  const res = await cdpSend("Runtime.evaluate", {
    expression,
    returnByValue: true,
    awaitPromise: Boolean(awaitPromise),
  });
  if (res.exceptionDetails) {
    const det = res.exceptionDetails;
    const msg =
      (det.exception && (det.exception.description || det.exception.value)) ||
      det.text ||
      "Evaluation exception";
    throw new Error(`JS eval failed: ${msg}`);
  }
  return res.result ? res.result.value : undefined;
}

async function handleCommand(cmd) {
  const op = cmd.op;
  if (op === "ping") {
    return { pong: true };
  }
  if (op === "cdp") {
    return await cdpSend(cmd.method, cmd.params || {});
  }
  if (op === "eval") {
    return await evalJs(cmd.expression, cmd.awaitPromise);
  }
  if (op === "goto") {
    const timeoutMs = Number(cmd.timeoutMs || 60000);
    let settled = false;
    let timer = null;
    let resolveLoad = null;
    const waiter = () => {
      if (settled) return true;
      settled = true;
      if (timer) clearTimeout(timer);
      if (resolveLoad) resolveLoad(true);
      return true;
    };
    const loadPromise = new Promise((resolve) => {
      resolveLoad = resolve;
      timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        removeEventWaiter("Page.loadEventFired", waiter);
        resolve(false);
      }, timeoutMs);
      pushEventWaiter("Page.loadEventFired", waiter);
    });
    const navRes = await cdpSend("Page.navigate", { url: cmd.url });
    if (navRes && navRes.errorText) {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        removeEventWaiter("Page.loadEventFired", waiter);
      }
      throw new Error(`Navigation error for ${cmd.url}: ${navRes.errorText}`);
    }
    if (!navRes || !navRes.loaderId) {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        removeEventWaiter("Page.loadEventFired", waiter);
      }
      return { ...(navRes || {}), sameDocument: true };
    }
    const loaded = await loadPromise;
    if (!loaded) {
      const rs = await evalJs("document.readyState");
      if (rs !== "complete" && rs !== "interactive") {
        throw new Error(`Navigation timed out at readyState=${rs} for ${cmd.url}`);
      }
    }
    return { ...navRes, sameDocument: false };
  }
  if (op === "reload") {
    const timeoutMs = Number(cmd.timeoutMs || 60000);
    let settled = false;
    let timer = null;
    let resolveLoad = null;
    const waiter = () => {
      if (settled) return true;
      settled = true;
      if (timer) clearTimeout(timer);
      if (resolveLoad) resolveLoad(true);
      return true;
    };
    const loadPromise = new Promise((resolve) => {
      resolveLoad = resolve;
      timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        removeEventWaiter("Page.loadEventFired", waiter);
        resolve(false);
      }, timeoutMs);
      pushEventWaiter("Page.loadEventFired", waiter);
    });
    await cdpSend("Page.reload", { ignoreCache: Boolean(cmd.ignoreCache ?? true) });
    const loaded = await loadPromise;
    if (!loaded) {
      const rs = await evalJs("document.readyState");
      if (rs !== "complete" && rs !== "interactive") {
        throw new Error(`Reload timed out at readyState=${rs}`);
      }
    }
    return { reloaded: true };
  }
  if (op === "setViewport") {
    await cdpSend("Emulation.setDeviceMetricsOverride", {
      width: Number(cmd.width),
      height: Number(cmd.height),
      deviceScaleFactor: Number(cmd.deviceScaleFactor || 1),
      mobile: Boolean(cmd.mobile),
    });
    await evalJs("window.dispatchEvent(new Event('resize')); true;");
    return { width: Number(cmd.width), height: Number(cmd.height) };
  }
  if (op === "click") {
    const selJson = JSON.stringify(cmd.selector);
    const allowOccluded = Boolean(cmd.allowOccluded);
    const hit = await evalJs(`(() => {
      const el = document.querySelector(${selJson});
      if (!el) return { ok: false, error: "Element not found: " + ${selJson} };
      el.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) {
        return { ok: false, error: "Element has zero size: " + ${selJson} };
      }
      const x = rect.left + rect.width / 2;
      const y = rect.top + rect.height / 2;
      const topEl = document.elementFromPoint(x, y);
      const hitOk = Boolean(topEl && (el === topEl || el.contains(topEl) || topEl.contains(el)));
      return {
        ok: hitOk || ${allowOccluded},
        hitOk,
        x,
        y,
        topTag: topEl ? (topEl.tagName + (topEl.id ? "#" + topEl.id : "")) : null,
        error: hitOk ? null : ("Pointer hit-test occluded by " + (topEl ? topEl.outerHTML.slice(0, 120) : "null"))
      };
    })()`);
    if (!hit || !hit.ok) {
      throw new Error((hit && hit.error) || `Click failed for ${cmd.selector}`);
    }
    const x = hit.x;
    const y = hit.y;
    await cdpSend("Input.dispatchMouseEvent", { type: "mouseMoved", x, y, button: "none" });
    await cdpSend("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1 });
    await cdpSend("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1 });
    await evalJs("new Promise((resolve) => setTimeout(resolve, 0))", true);
    return { clicked: cmd.selector, x, y };
  }
  if (op === "key") {
    const key = String(cmd.key);
    const code = String(cmd.code || key);
    const vk = Number(cmd.windowsVirtualKeyCode || 0);
    await cdpSend("Input.dispatchKeyEvent", {
      type: "keyDown",
      key,
      code,
      windowsVirtualKeyCode: vk,
    });
    await cdpSend("Input.dispatchKeyEvent", {
      type: "keyUp",
      key,
      code,
      windowsVirtualKeyCode: vk,
    });
    return { pressed: key };
  }
  if (op === "drainEvents") {
    return { errors: capturedErrors.splice(0) };
  }
  if (op === "close") {
    return { closing: true };
  }
  throw new Error(`Unknown CDP driver op: ${op}`);
}

ws.addEventListener("open", async () => {
  try {
    await cdpSend("Page.enable");
    await cdpSend("Runtime.enable");
    await cdpSend("Network.enable");
    await cdpSend("Log.enable");
    await cdpSend("Page.addScriptToEvaluateOnNewDocument", { source: FETCH_HOOK_JS });
    process.stdout.write(JSON.stringify({ ready: true }) + "\n");
  } catch (err) {
    console.error("CDP init failed:", err);
    process.exit(1);
  }
});

ws.addEventListener("error", (err) => {
  console.error("CDP WebSocket error:", err);
  for (const [, handlers] of pending.entries()) {
    handlers.reject(new Error(`CDP WebSocket error: ${err}`));
  }
  pending.clear();
  process.exit(1);
});

ws.addEventListener("close", (ev) => {
  for (const [, handlers] of pending.entries()) {
    handlers.reject(new Error(`CDP WebSocket closed unexpectedly (code=${ev.code})`));
  }
  pending.clear();
  process.exit(1);
});

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let cmd;
  try {
    cmd = JSON.parse(trimmed);
  } catch (err) {
    process.stdout.write(JSON.stringify({ id: null, ok: false, error: `Invalid JSON: ${err}` }) + "\n");
    return;
  }
  const id = cmd.id;
  try {
    const result = await handleCommand(cmd);
    process.stdout.write(JSON.stringify({ id, ok: true, result }) + "\n");
    if (cmd.op === "close") {
      try {
        ws.close();
      } catch {
        // ignore
      }
      process.exit(0);
    }
  } catch (err) {
    process.stdout.write(
      JSON.stringify({ id, ok: false, error: err instanceof Error ? err.message : String(err) }) + "\n"
    );
  }
});
