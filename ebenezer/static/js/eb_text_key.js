/**
 * Ebenezer Money Canonical Text Key (`eb_text_key.js`) — DOM-free twin of `ebenezer/text_keys.py`.
 *
 * `display(val)`: NFC + collapse whitespace runs to one space + strip both ends (case kept).
 * `key(val)`: `display(val).toLowerCase()` (Unicode default lowercase, same as Python `str.lower()`).
 *
 * Whitespace is exactly the 29 code points Python `str.split()` uses (U+0009–000D, U+001C–001F,
 * U+0020, U+0085, U+00A0, U+1680, U+2000–200A, U+2028, U+2029, U+202F, U+205F, U+3000). I use an
 * explicit class instead of `\s` / `trim()` because JS `\s` adds U+FEFF and drops U+001C–001F and
 * U+0085. Falsy inputs (`null`, `undefined`, `""`, `0`, `false`) map to `""`, matching Python.
 *
 * Loaded before `eb_core.js`, which mounts it as `WC.text`. Parity with Python is locked by
 * `tests/test_text_key_parity.py`.
 */
(function () {
  "use strict";

  const WS_RUN_RE = /[\u0009-\u000D\u001C-\u001F\u0020\u0085\u00A0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000]+/g;
  const ASCII_SPACE = 32;

  function display(val) {
    if (!val) return "";
    const collapsed = String(val).normalize("NFC").replace(WS_RUN_RE, " ");
    let start = 0;
    let end = collapsed.length;
    if (end > 0 && collapsed.charCodeAt(0) === ASCII_SPACE) start = 1;
    if (end > start && collapsed.charCodeAt(end - 1) === ASCII_SPACE) end -= 1;
    return collapsed.slice(start, end);
  }

  function key(val) {
    return display(val).toLowerCase();
  }

  const root = typeof window !== "undefined" ? window : globalThis;
  root.EB_TEXT_KEY = Object.freeze({ key, display });
})();
