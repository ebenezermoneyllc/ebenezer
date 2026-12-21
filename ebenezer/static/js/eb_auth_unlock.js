/**
 * Non-loopback passcode unlock client script (`eb_auth_unlock.js`).
 * Loaded as an external script under strict `script-src 'self'` CSP with zero inline scripts
 * and zero raw hex or rgba literals.
 */
(function () {
  "use strict";

  const formEl = document.getElementById("eb-unlock-form");
  const inputEl = document.getElementById("eb-unlock-passcode-input");
  const toggleBtn = document.getElementById("btn-eb-unlock-toggle-visibility");
  const errorEl = document.getElementById("eb-unlock-error");
  const submitBtn = document.getElementById("btn-eb-unlock-submit");

  function setErrorMessage(msg) {
    if (!errorEl) return;
    const clean = String(msg || "").trim();
    if (!clean) {
      errorEl.textContent = "";
      errorEl.hidden = true;
      return;
    }
    errorEl.textContent = clean;
    errorEl.hidden = false;
  }

  if (toggleBtn && inputEl) {
    toggleBtn.addEventListener("click", () => {
      const showing = inputEl.type === "text";
      inputEl.type = showing ? "password" : "text";
      toggleBtn.textContent = showing ? "Show" : "Hide";
      toggleBtn.setAttribute("aria-pressed", showing ? "false" : "true");
      toggleBtn.setAttribute("aria-label", showing ? "Show passcode" : "Hide passcode");
      inputEl.focus();
    });
  }

  if (inputEl) {
    inputEl.addEventListener("input", () => {
      if (errorEl && !errorEl.hidden) {
        setErrorMessage("");
      }
    });
  }

  if (formEl && inputEl) {
    formEl.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const rawPasscode = String(inputEl.value || "").trim();
      if (!rawPasscode) {
        setErrorMessage("Enter the local access passcode shown in Settings on the host computer.");
        inputEl.focus();
        return;
      }

      setErrorMessage("");
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Unlocking…";
      }

      try {
        const resp = await fetch("/api/auth/unlock", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "application/json",
          },
          credentials: "same-origin",
          body: JSON.stringify({ passcode: rawPasscode }),
        });

        let payload = null;
        try {
          payload = await resp.json();
        } catch (_) {
          payload = null;
        }

        if (resp.ok && payload && payload.authenticated) {
          window.location.replace("/");
          return;
        }

        const detail =
          (payload && typeof payload.detail === "string" && payload.detail.trim()) ||
          (resp.status === 429
            ? "Too many failed passcode attempts. Wait a moment and try again."
            : "Invalid access passcode.");
        setErrorMessage(detail);
        inputEl.focus();
        if (typeof inputEl.select === "function") {
          inputEl.select();
        }
      } catch (_) {
        setErrorMessage("Could not reach Ebenezer Money to verify passcode. Check your network connection.");
      } finally {
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = "Unlock Ebenezer Money";
        }
      }
    });
  }
})();
