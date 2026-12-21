"""
Canonical Text-Key Normalizer (single owner for payee, autocomplete, register search & `EB_LOWER`).

I keep exactly one Python definition of the text key here, mirrored 1-to-1 by `WC.text.key` /
`WC.text.display` in `ebenezer/static/js/eb_text_key.js` and locked by
`tests/test_text_key_parity.py` (Python ↔ Node parity over every assigned code point).

Steps, in order:

1. Unicode `NFC` composition (so `"Cafe\\u0301"` and `"Café"` compare equal).
2. Whitespace collapse: split on the 29 code points Python `str.split()` treats as whitespace
   (U+0009–000D, U+001C–001F, U+0020, U+0085, U+00A0, U+1680, U+2000–200A, U+2028, U+2029,
   U+202F, U+205F, U+3000), drop empty runs, and join with one ASCII space. U+FEFF is not
   whitespace and is preserved.
3. Key only: Unicode default lowercase (`str.lower()`, identical to JS `toLowerCase()`), not
   `casefold()`, so `"ß"` stays `"ß"` and `"İ"` lowers to `"i̇"` in both languages.

Falsy inputs (`None`, `""`, `0`, `0.0`, `False`) map to `""`, matching the historical
`EB_LOWER` (`str(v or "")`) and JS `String(val || "")` treatment so SQLite integer `0` cells keep
sorting and matching as blank text.

This module is a stdlib-only leaf (zero `ebenezer.*` imports) so `ebenezer/db/connection.py`
can register it as the SQLite `EB_LOWER` scalar without import cycles.
"""

from __future__ import annotations

import unicodedata

__all__ = [
    "normalize_display_text",
    "normalize_nfc_text",
    "normalize_text_key",
    "sanitize_csv_text_cell",
]

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def normalize_nfc_text(value: object, *, strip: bool = False) -> str:
    """
    Returns Unicode `NFC`-composed text while preserving internal whitespace and newlines
    (for statement payees, multiline memos, and external IDs). `None` returns `""`.
    """
    if value is None:
        return ""
    composed = unicodedata.normalize("NFC", str(value))
    return composed.strip() if strip else composed


def normalize_display_text(value: object) -> str:
    """
    Returns the case-preserving display form of `value`: `NFC` + whitespace runs collapsed to
    one space + leading/trailing whitespace stripped.

    Falsy inputs (`None`, `""`, `0`, `0.0`, `False`) return `""`.
    """
    if not value:
        return ""
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def normalize_text_key(value: object) -> str:
    """
    Returns the canonical comparison key of `value`: `normalize_display_text(value).lower()`.

    Used by the SQLite `EB_LOWER` scalar, payee rule matching/storage, payee autocomplete, and
    register search tokens. Falsy inputs return `""`.
    """
    return normalize_display_text(value).lower()


def sanitize_csv_text_cell(val: object) -> str:
    """
    Neutralizes spreadsheet formula injection (`=`, `+`, `-`, `@`, `\\t`, `\\r`) on string/text
    cells by prefixing `'`, while leaving genuine numeric cells formatted natively as numbers.
    """
    if val is None:
        return ""
    s = str(val)
    if not s:
        return ""
    if (
        s.startswith(_CSV_FORMULA_PREFIXES)
        or s.lstrip(" ").startswith(_CSV_FORMULA_PREFIXES)
        or s.lstrip(" \t\r\n").startswith(("=", "+", "-", "@"))
    ):
        return "'" + s
    return s
