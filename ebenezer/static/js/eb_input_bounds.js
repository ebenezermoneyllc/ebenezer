/**
 * Ebenezer Money User-Input Bounds Runtime (`eb_input_bounds.js`)
 *
 * Single client-side consumer for `/api/runtime-config` -> `defaults.bounds`
 * (introspected from Pydantic `Field` metadata in `ebenezer/models.py`).
 * Hydrates declarative `[data-bound]` attributes on `<input>` and `<textarea>`
 * elements before tab initialization and exposes `window.WC.bounds` helpers
 * with zero restated bound literals in JavaScript.
 */
(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before eb_input_bounds.js");
  }

  let FETCHED_BOUNDS_OVERRIDE = null;

  function escapeAttr(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/"/g, "&quot;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function raw() {
    const candidate =
      WC.state?.runtimeConfig?.defaults?.bounds ||
      (typeof WC.defaults === "function" ? WC.defaults()?.bounds : null) ||
      FETCHED_BOUNDS_OVERRIDE;
    if (!candidate || typeof candidate !== "object") {
      throw new Error(
        "Ebenezer Money user-input bounds are missing from runtimeConfig.defaults.bounds."
      );
    }
    return candidate;
  }

  function range(key) {
    const b = raw();
    const pair = b[key];
    if (!Array.isArray(pair) || pair.length < 2) {
      throw new Error(`Missing or invalid range bound '${key}' in runtime-config bounds.`);
    }
    const lo = Number(pair[0]);
    const hi = Number(pair[1]);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      throw new Error(`Non-finite range bound '${key}' in runtime-config bounds.`);
    }
    return [lo, hi];
  }

  function min(key) {
    const b = raw();
    const entry = b[key];
    const val = Array.isArray(entry) ? Number(entry[0]) : Number(entry);
    if (!Number.isFinite(val)) {
      throw new Error(`Missing or non-finite min bound '${key}' in runtime-config bounds.`);
    }
    return val;
  }

  function max(key) {
    const b = raw();
    const entry = b[key];
    const val = Array.isArray(entry) ? Number(entry[1]) : Number(entry);
    if (!Number.isFinite(val)) {
      throw new Error(`Missing or non-finite max bound '${key}' in runtime-config bounds.`);
    }
    return val;
  }

  function maxLen(key) {
    const b = raw();
    const val = Number(b[key]);
    if (!Number.isInteger(val) || val <= 0) {
      throw new Error(`Missing or invalid maxLen bound '${key}' in runtime-config bounds.`);
    }
    return val;
  }

  function controlSpec(token) {
    const controls = raw().controls;
    const spec = controls && typeof controls === "object" ? controls[token] : null;
    if (!spec || typeof spec !== "object") {
      throw new Error(`Unknown declarative data-bound token '${token}'.`);
    }
    return {
      min: spec.min,
      max: spec.max,
      step: spec.step,
      minlength: spec.minlength,
      maxlength: spec.maxlength,
    };
  }

  function attrs(token) {
    const spec = controlSpec(token);
    const parts = [`data-bound="${escapeAttr(token)}"`];
    for (const attrName of ["min", "max", "step", "minlength", "maxlength"]) {
      const val = spec[attrName];
      if (val !== undefined && val !== null && val !== "") {
        parts.push(`${attrName}="${escapeAttr(val)}"`);
      }
    }
    return parts.join(" ");
  }

  function applyElementBound(el) {
    if (!el || typeof el.getAttribute !== "function" || typeof el.setAttribute !== "function") {
      return;
    }
    const token = el.getAttribute("data-bound");
    if (!token) return;
    const spec = controlSpec(token);
    for (const attrName of ["min", "max", "minlength", "maxlength"]) {
      const val = spec[attrName];
      if (val !== undefined && val !== null && val !== "") {
        el.setAttribute(attrName, String(val));
      }
    }
    if (spec.step !== undefined && spec.step !== null && spec.step !== "") {
      el.setAttribute("step", String(spec.step));
    }
  }

  function applyInputBounds(root) {
    const target = root || (typeof document !== "undefined" ? document : null);
    if (!target) return;
    if (typeof target.getAttribute === "function" && target.getAttribute("data-bound")) {
      applyElementBound(target);
    }
    if (typeof target.querySelectorAll === "function") {
      const nodes = target.querySelectorAll("[data-bound]");
      for (const el of nodes) {
        applyElementBound(el);
      }
    }
  }

  function birthYearRange(nowYr) {
    const resolvedYr = Number.isFinite(Number(nowYr))
      ? Math.trunc(Number(nowYr))
      : Number(WC.fmt.todayIsoLocal().slice(0, 4));
    const [schemaMin] = range("birth_year_schema");
    const [minAgeOffset, maxAgeOffset] = range("age_offset_bounds");
    return [Math.max(schemaMin, resolvedYr - maxAgeOffset), resolvedYr - minAgeOffset];
  }

  async function initInputBoundsOnDomReady() {
    const hasEmbedded = Boolean(
      WC.state?.runtimeConfig?.defaults?.bounds ||
        (typeof WC.defaults === "function" && WC.defaults()?.bounds) ||
        FETCHED_BOUNDS_OVERRIDE
    );
    if (!hasEmbedded && WC.api && typeof WC.api.fetchJson === "function") {
      const rt = await WC.api.fetchJson("/api/runtime-config");
      if (rt && rt.defaults && rt.defaults.bounds) {
        FETCHED_BOUNDS_OVERRIDE = rt.defaults.bounds;
        if (WC.state && WC.state.runtimeConfig && typeof WC.state.runtimeConfig === "object") {
          WC.state.runtimeConfig.defaults = {
            ...(WC.state.runtimeConfig.defaults || {}),
            ...rt.defaults,
          };
        }
      }
    }
    if (typeof document !== "undefined") {
      applyInputBounds(document);
    }
  }

  WC.bounds = {
    raw,
    range,
    min,
    max,
    maxLen,
    controlSpec,
    attrs,
    applyInputBounds,
    birthYearRange,
  };

  if (typeof WC.registerCoreInit === "function") {
    WC.registerCoreInit(initInputBoundsOnDomReady);
  }
})();
