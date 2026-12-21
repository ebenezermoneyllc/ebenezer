"""
Strategy configuration loader for Ebenezer Money (`ebenezer/data/strategies.json`).
Reads bundled strategy definitions strictly from package data with zero external filesystem writes.
"""

import copy
import functools
import json
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ebenezer.config import (
    CALC_MAX_STOP_LOSS,
    CALC_MAX_TREND_WINDOW,
    CALC_MIN_STOP_LOSS,
    CALC_MIN_TREND_WINDOW,
    DEFAULT_DEFENSIVE_SWEEP_TICKER,
    DEFAULT_RETIREMENT_RETURN_BASIS,
    DEFAULT_TREND_RULE,
    InvalidInputError,
    MODEL_PORTFOLIOS,
    STRATEGY_CONFIG_PATH,
    STRATEGY_EXCESS_RETURN_MMA,
    STRATEGY_EXCESS_RETURN_SMA,
    STRATEGY_MA,
    TREND_ASSET_CATEGORIES,
    VALID_RETIREMENT_RETURN_BASES,
    require_finite_float,
    require_int,
)


@functools.lru_cache(maxsize=4)
def _load_cached_strategies_json(path_str: str) -> Dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


def load_strategies() -> Dict[str, Any]:
    """Loads the bundled strategy configuration from `ebenezer/data/strategies.json`."""
    if not STRATEGY_CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Bundled strategy config not found at {STRATEGY_CONFIG_PATH}")
    return _load_cached_strategies_json(str(STRATEGY_CONFIG_PATH))


@functools.lru_cache(maxsize=1)
def _cached_raw_strategies_json() -> Dict[str, Any]:
    if not STRATEGY_CONFIG_PATH.is_file():
        raise RuntimeError(f"Required strategy configuration file is missing: {STRATEGY_CONFIG_PATH}")
    data = json.loads(STRATEGY_CONFIG_PATH.read_text(encoding="utf-8"))
    investing = data.get("investing")
    if not isinstance(investing, dict):
        raise RuntimeError("Invalid strategies.json: top-level 'investing' dictionary is missing.")
    for cat in TREND_ASSET_CATEGORIES:
        cat_block = investing.get(cat)
        if not isinstance(cat_block, dict):
            raise RuntimeError(f"Invalid strategies.json: missing asset category '{cat}'.")
        for strat_key in (STRATEGY_MA, STRATEGY_EXCESS_RETURN_SMA, STRATEGY_EXCESS_RETURN_MMA):
            rows = cat_block.get(strat_key)
            if not isinstance(rows, list) or not rows:
                raise RuntimeError(f"Invalid strategies.json: missing '{strat_key}' in category '{cat}'.")
        if len(cat_block[STRATEGY_EXCESS_RETURN_MMA]) != 3:
            raise RuntimeError(
                f"Invalid strategies.json: '{STRATEGY_EXCESS_RETURN_MMA}' in '{cat}' must have 3 bands."
            )
    return data


def load_default_investing_strategies() -> Dict[str, Dict[str, Any]]:
    """Returns a deep copy of the canonical `investing` trend-following configuration from `strategies.json`."""
    investing = _cached_raw_strategies_json()["investing"]
    out: Dict[str, Dict[str, Any]] = {}
    for cat in TREND_ASSET_CATEGORIES:
        src = investing[cat]
        out[cat] = {
            "tickers": list(src.get("tickers") or []),
            STRATEGY_MA: copy.deepcopy(src[STRATEGY_MA]),
            STRATEGY_EXCESS_RETURN_SMA: copy.deepcopy(src[STRATEGY_EXCESS_RETURN_SMA]),
            STRATEGY_EXCESS_RETURN_MMA: copy.deepcopy(src[STRATEGY_EXCESS_RETURN_MMA]),
        }
    return out


def _validate_window_int(raw: Any, label: str) -> int:
    return require_int(
        raw,
        label,
        min_value=CALC_MIN_TREND_WINDOW,
        max_value=CALC_MAX_TREND_WINDOW,
        allow_integral_float=True,
    )


def _validate_stop_loss_float(raw: Any, label: str) -> float:
    return round(
        require_finite_float(
            raw,
            label,
            min_value=CALC_MIN_STOP_LOSS,
            max_value=CALC_MAX_STOP_LOSS,
        ),
        4,
    )


def validate_and_merge_trend_strategies(
    raw_overrides: Any,
    *,
    strict: bool = True,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], Dict[str, Dict[str, Any]]]:
    """
    Validates optional per-category trend-strategy overrides (`MA`, `SMA`, `MMA`) and merges
    them onto `load_default_investing_strategies()`.

    Returns `(canonical_overrides_dict, merged_investing_strategies)`.
    """
    merged = load_default_investing_strategies()
    if raw_overrides is None or raw_overrides == "" or raw_overrides == {}:
        return {}, merged

    if isinstance(raw_overrides, str):
        try:
            parsed = json.loads(raw_overrides)
        except json.JSONDecodeError as exc:
            if strict:
                raise ValueError(f"Invalid trend_strategy_overrides JSON: {exc}") from exc
            return {}, merged
    elif isinstance(raw_overrides, Mapping):
        parsed = dict(raw_overrides)
    else:
        if strict:
            raise ValueError(
                "trend_strategy_overrides must be a JSON object mapping asset categories to strategy rules."
            )
        return {}, merged

    if not isinstance(parsed, dict):
        if strict:
            raise ValueError("trend_strategy_overrides must be a JSON object.")
        return {}, merged

    clean_overrides: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    allowed_strats = (STRATEGY_MA, STRATEGY_EXCESS_RETURN_SMA, STRATEGY_EXCESS_RETURN_MMA)
    strat_alias_map = {
        "MA": STRATEGY_MA,
        "SMA": STRATEGY_EXCESS_RETURN_SMA,
        "MMA": STRATEGY_EXCESS_RETURN_MMA,
    }

    for cat_key, cat_val in parsed.items():
        if cat_key not in TREND_ASSET_CATEGORIES:
            if strict:
                raise ValueError(
                    f"Unknown trend asset category '{cat_key}'. Expected one of {list(TREND_ASSET_CATEGORIES)}."
                )
            continue
        if not isinstance(cat_val, Mapping):
            if strict:
                raise ValueError(f"Overrides for '{cat_key}' must be an object.")
            continue

        cat_clean: Dict[str, List[Dict[str, Any]]] = {}
        for raw_strat_key, bands_raw in cat_val.items():
            strat_key = strat_alias_map.get(str(raw_strat_key).strip().upper(), raw_strat_key)
            if strat_key not in allowed_strats:
                if strict:
                    raise ValueError(
                        f"Unknown strategy key '{raw_strat_key}' in '{cat_key}'. Expected one of {list(allowed_strats)}."
                    )
                continue
            if strat_key in (STRATEGY_MA, STRATEGY_EXCESS_RETURN_SMA) and isinstance(bands_raw, Mapping):
                bands_raw = [bands_raw]
            if not isinstance(bands_raw, list):
                if strict:
                    raise ValueError(f"'{strat_key}' in '{cat_key}' must be a list of band objects.")
                continue

            if strat_key in (STRATEGY_MA, STRATEGY_EXCESS_RETURN_SMA):
                if len(bands_raw) != 1 or not isinstance(bands_raw[0], Mapping):
                    if strict:
                        raise ValueError(f"'{strat_key}' in '{cat_key}' must contain exactly 1 band object.")
                    continue
                b0 = bands_raw[0]
                ma_s = _validate_window_int(b0.get("ma_short"), f"{cat_key} {strat_key} ma_short")
                ma_l = _validate_window_int(b0.get("ma_long"), f"{cat_key} {strat_key} ma_long")
                if strat_key == STRATEGY_MA and ma_s >= ma_l:
                    raise ValueError(
                        f"{cat_key} 50/200-Day Moving Average requires short window ({ma_s}d) < long window ({ma_l}d)."
                    )
                sl = _validate_stop_loss_float(b0.get("stop_loss"), f"{cat_key} {strat_key} stop_loss")
                band_clean = [
                    {
                        "ma_short": ma_s,
                        "ma_long": ma_l,
                        "stop_loss": sl,
                        "percent_of_portfolio": 100.0,
                    }
                ]
                cat_clean[strat_key] = band_clean
                merged[cat_key][strat_key] = copy.deepcopy(band_clean)
            else:
                if len(bands_raw) != 3 or any(not isinstance(item, Mapping) for item in bands_raw):
                    if strict:
                        raise ValueError(f"'{strat_key}' in '{cat_key}' must contain exactly 3 band objects.")
                    continue
                mma_clean: List[Dict[str, Any]] = []
                weights_raw: List[float] = []
                for idx_b, b_item in enumerate(bands_raw):
                    ma_s = _validate_window_int(
                        b_item.get("ma_short"), f"{cat_key} MMA Band {idx_b + 1} ma_short"
                    )
                    ma_l = _validate_window_int(
                        b_item.get("ma_long"), f"{cat_key} MMA Band {idx_b + 1} ma_long"
                    )
                    sl = _validate_stop_loss_float(
                        b_item.get("stop_loss"), f"{cat_key} MMA Band {idx_b + 1} stop_loss"
                    )
                    w_f = require_finite_float(
                        b_item.get("percent_of_portfolio"),
                        f"{cat_key} MMA Band {idx_b + 1} weight",
                        min_value=0.0,
                        max_value=100.0,
                        unit="%",
                    )
                    weights_raw.append(w_f)
                    mma_clean.append(
                        {
                            "ma_short": ma_s,
                            "ma_long": ma_l,
                            "stop_loss": sl,
                            "percent_of_portfolio": w_f,
                        }
                    )
                w_sum = sum(weights_raw)
                if abs(w_sum - 100.0) > 0.25:
                    raise ValueError(
                        f"{cat_key} MMA band weights must sum to 100% (got {w_sum:.2f}%)."
                    )
                for idx_b in range(3):
                    mma_clean[idx_b]["percent_of_portfolio"] = (weights_raw[idx_b] / w_sum) * 100.0
                cat_clean[strat_key] = mma_clean
                merged[cat_key][strat_key] = copy.deepcopy(mma_clean)

        if cat_clean:
            clean_overrides[cat_key] = cat_clean

    return clean_overrides, merged


def normalize_trend_rule(raw_rule: Any, *, strict: bool = False) -> str:
    """
    Normalizes a sleeve or profile trend-rule string to `'none'`, `'MA'`, `'SMA'`, or `'MMA'`.
    When `strict=True`, raises `ValueError` on unrecognized inputs; otherwise returns `DEFAULT_TREND_RULE`.
    """
    clean = str(raw_rule if raw_rule is not None else "").strip()
    if not clean:
        if strict:
            raise ValueError(f"Invalid trend_rule '{raw_rule}'. Expected 'none', 'MA', 'SMA', or 'MMA'.")
        return DEFAULT_TREND_RULE
    if clean.lower() == "none":
        return "none"
    upper = clean.upper()
    if upper in ("MA", "50/200", "50_200"):
        return "MA"
    if upper in ("SMA", "MMA"):
        return upper
    if strict:
        raise ValueError(f"Invalid trend_rule '{raw_rule}'. Expected 'none', 'MA', 'SMA', or 'MMA'.")
    return DEFAULT_TREND_RULE


def build_model_portfolio_presets() -> Dict[str, Dict[str, Any]]:
    """Derives built-in template presets directly from the single `MODEL_PORTFOLIOS` registry."""
    presets: Dict[str, Dict[str, Any]] = {}
    for mp_spec in MODEL_PORTFOLIOS.values():
        for preset_id, rule_code, preset_label in mp_spec.get("preset_variants", ()):
            sleeves_out = [
                {
                    "ticker": str(s["ticker"]),
                    "target_weight_pct": float(s["target_weight_pct"]),
                    "trend_rule": "none" if s.get("always_buy_and_hold") else rule_code,
                }
                for s in mp_spec["sleeves"]
            ]
            presets[preset_id] = {
                "id": preset_id,
                "label": preset_label,
                "model_portfolio_id": mp_spec["id"],
                "sleeves": sleeves_out,
            }
    return presets


def normalize_retirement_return_basis(raw_basis: Any, *, strict: bool = False) -> str:
    """
    Normalizes a `user_profile.retirement_return_basis` identifier to one of
    `VALID_RETIREMENT_RETURN_BASES` or `'saved:<id>'`.
    When `strict=True`, raises `ValueError` on unrecognized inputs; otherwise returns `'auto'`.
    """
    clean = str(raw_basis if raw_basis is not None else "").strip()
    if not clean:
        if strict:
            raise ValueError(
                f"Invalid retirement_return_basis '{raw_basis}'. Expected one of "
                f"{sorted(VALID_RETIREMENT_RETURN_BASES)} or 'saved:<id>'."
            )
        return DEFAULT_RETIREMENT_RETURN_BASIS
    lower = clean.lower()
    if lower in VALID_RETIREMENT_RETURN_BASES:
        return lower
    if lower.startswith("saved:"):
        saved_id = clean[6:].strip()
        if saved_id and len(saved_id) <= 80:
            return f"saved:{saved_id}"
        if strict:
            raise ValueError(
                f"Invalid retirement_return_basis '{raw_basis}'. Expected non-empty strategy ID after 'saved:'."
            )
        return DEFAULT_RETIREMENT_RETURN_BASIS
    if strict:
        raise ValueError(
            f"Invalid retirement_return_basis '{raw_basis}'. Expected one of "
            f"{sorted(VALID_RETIREMENT_RETURN_BASES)} or 'saved:<id>'."
        )
    return DEFAULT_RETIREMENT_RETURN_BASIS


def normalize_portfolio_strategy_source(raw: Any, *, strict: bool = False) -> str:
    """
    Validates and normalizes `portfolios.strategy_source` to `""`, `"preset:<preset_id>"`
    (where `<preset_id>` is in `build_model_portfolio_presets()`), or `"saved:<id>"`
    (non-empty trimmed ID `<= 80` chars with zero whitespace or control characters).
    Raises `InvalidInputError` (`ValueError`) on malformed values when `strict=True`,
    or returns `""` when `strict=False`.
    """
    if raw is None:
        return ""
    if isinstance(raw, bool) or not isinstance(raw, str):
        if strict:
            raise InvalidInputError(
                f"Invalid portfolio strategy_source {raw!r}: expected string."
            )
        return ""
    clean = raw.strip()
    if not clean:
        return ""
    if clean.startswith("preset:"):
        preset_id = clean[len("preset:") :].strip()
        if preset_id and preset_id in build_model_portfolio_presets():
            return f"preset:{preset_id}"
        if strict:
            raise InvalidInputError(
                f"Invalid portfolio strategy_source '{raw}': unknown preset '{preset_id}'."
            )
        return ""
    if clean.startswith("saved:"):
        saved_id = clean[len("saved:") :].strip()
        if (
            saved_id
            and len(saved_id) <= 80
            and not any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in saved_id)
        ):
            return f"saved:{saved_id}"
        if strict:
            raise InvalidInputError(
                f"Invalid portfolio strategy_source '{raw}': expected 'saved:<id>' with 1..80 printable non-whitespace characters."
            )
        return ""
    if strict:
        raise InvalidInputError(
            f"Invalid portfolio strategy_source '{raw}': expected '', 'preset:<preset_id>', or 'saved:<id>'."
        )
    return ""


YAHOO_TICKER_SYNTAX_RE = re.compile(r"^[A-Z0-9.\-^]{1,16}$")


def is_cusip_identifier(ticker: str) -> bool:
    """Returns True when `ticker` is a 9-character alphanumeric CUSIP identifier containing digits."""
    sym = (ticker or "").strip().upper()
    return len(sym) == 9 and sym.isalnum() and any(ch.isdigit() for ch in sym)


def is_synthetic_security_identifier(ticker: str) -> bool:
    """Returns True for Moneydance synthetic IDs (`MD_*`) or 9-character CUSIPs (`DRY-24`)."""
    sym = (ticker or "").strip().upper()
    return sym.startswith("MD_") or is_cusip_identifier(sym)


def is_yahoo_quotable_ticker(ticker: str) -> bool:
    """
    Returns True when `ticker` is a valid non-cash public Yahoo Finance symbol (`^[A-Z0-9.\\-^]{1,16}$`)
    and not `'CASH'`, `'MD_*'`, or a 9-character CUSIP (`DRY-24`).
    """
    sym = (ticker or "").strip().upper()
    if not sym or sym == "CASH" or is_synthetic_security_identifier(sym):
        return False
    return bool(YAHOO_TICKER_SYNTAX_RE.match(sym))


def validate_public_market_ticker(
    raw_sym: str,
    *,
    field_name: str = "ticker",
    allow_cash: bool = False,
) -> str:
    """
    Validates and returns an uppercase public market ticker symbol (or `'CASH'` when `allow_cash=True`),
    raising `ValueError` on empty strings, synthetic `'MD_*'` IDs, 9-character CUSIPs, or invalid syntax.
    """
    sym = (raw_sym or "").strip().upper()
    if not sym:
        raise ValueError(f"Invalid {field_name}: value cannot be empty.")
    if sym == "CASH":
        if allow_cash:
            return "CASH"
        raise ValueError(
            f"Invalid {field_name} '{sym}': synthetic or cash symbols are not allowed."
        )
    if sym.startswith("MD_"):
        msg_suffix = (
            "synthetic identifiers are not allowed."
            if allow_cash
            else "synthetic or cash symbols are not allowed."
        )
        raise ValueError(f"Invalid {field_name} '{sym}': {msg_suffix}")
    if is_cusip_identifier(sym):
        raise ValueError(f"Invalid {field_name} '{sym}': CUSIP identifiers are not supported.")
    if not YAHOO_TICKER_SYNTAX_RE.match(sym):
        expected_desc = (
            "'CASH' or 1-16 characters (A-Z, 0-9, '.', '-', '^')"
            if allow_cash
            else "1-16 characters (A-Z, 0-9, '.', '-', '^')"
        )
        raise ValueError(f"Invalid {field_name} '{sym}'. Expected {expected_desc}.")
    return sym


def normalize_defensive_sweep_ticker(raw: Any, *, strict: bool = True) -> str:
    """
    Normalizes `user_profile.defensive_sweep_ticker` to `'CASH'` or an uppercase
    ticker symbol matching `^[A-Z0-9.\\-^]{1,16}$` via `validate_public_market_ticker` (`DRY-24`).
    """
    if isinstance(raw, bool) or not isinstance(raw, str):
        if strict:
            raise ValueError(
                "Invalid defensive_sweep_ticker: expected a ticker string or 'CASH'."
            )
        return DEFAULT_DEFENSIVE_SWEEP_TICKER
    try:
        return validate_public_market_ticker(
            raw,
            field_name="defensive_sweep_ticker",
            allow_cash=True,
        )
    except ValueError:
        if strict:
            raise
        return DEFAULT_DEFENSIVE_SWEEP_TICKER


def format_trend_rule_label(rule: str) -> str:
    """Formats a canonical `trend_rule` code into its full plain-English display label."""
    norm = normalize_trend_rule(rule, strict=False)
    if norm == "MA":
        return "50/200-Day Moving Average"
    if norm == "SMA":
        return "Single Moving Average (SMA)"
    if norm == "MMA":
        return "Multi-Moving Average (MMA)"
    return "Buy & Hold"


def format_short_rule_label(rule: str) -> str:
    """Formats a canonical `trend_rule` code into its compact badge label."""
    norm = normalize_trend_rule(rule, strict=False)
    if norm == "MA":
        return "50/200-Day MA"
    if norm == "SMA":
        return "SMA"
    if norm == "MMA":
        return "MMA"
    return "Buy & Hold"


def summarize_portfolio_rule_label(port_sleeves: List[Dict[str, Any]]) -> str:
    """Summarizes distinct active trend rules across non-cash sleeves into a single display label."""
    rules_present = {
        normalize_trend_rule(str(s.get("trend_rule", "none")), strict=False)
        for s in port_sleeves
        if str(s.get("ticker", "")).strip().upper() not in ("CASH", "BIL")
    }
    if not rules_present or rules_present == {"none"}:
        return "Buy & Hold"
    if len(rules_present) == 1:
        return format_trend_rule_label(next(iter(rules_present)))
    ordered = [r for r in ("MMA", "SMA", "MA", "none") if r in rules_present]
    return " / ".join(format_short_rule_label(r) for r in ordered)


def format_signal_status(rule: str, latest_signal: float) -> str:
    """Formats a sleeve's `latest_signal` (`0.0..1.0`) into its human-readable status label."""
    norm = normalize_trend_rule(rule, strict=False)
    sig = max(0.0, min(1.0, float(latest_signal)))
    if norm == "none":
        return "Always Invested (100%)"
    if norm in ("MA", "SMA"):
        return "Invested (100%)" if sig >= 0.5 else "In Defensive Cash (0%)"
    bands_on = int(round(sig * 3.0))
    if bands_on >= 3:
        return "Invested (3/3 bands · 100%)"
    if bands_on == 2:
        return "Partial (2/3 bands · 67%)"
    if bands_on == 1:
        return "Partial (1/3 bands · 33%)"
    return "In Defensive Cash (0/3 bands · 0%)"


def resolve_investing_category_block(
    ticker: str,
    investing_strategies: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, Mapping[str, Any]]:
    """
    Resolves `(matched_category, category_block)` for `ticker` from `investing_strategies`
    (accepting either a direct `investing` category map or a full `strategies.json` dict,
    defaulting to `load_default_investing_strategies()`).
    """
    sym = (ticker or "").strip().upper()
    if not sym:
        raise ValueError("Ticker symbol cannot be empty.")

    if investing_strategies is None:
        investing_cfg: Mapping[str, Any] = load_default_investing_strategies()
    elif (
        isinstance(investing_strategies.get("investing"), Mapping)
        and "stock-etfs" not in investing_strategies
    ):
        investing_cfg = investing_strategies["investing"]
    else:
        investing_cfg = investing_strategies

    if "stock-etfs" not in investing_cfg or not isinstance(investing_cfg["stock-etfs"], Mapping):
        raise RuntimeError("Invalid investing strategies configuration: missing 'stock-etfs' category.")

    matched_cat = "stock-etfs"
    cat_block: Mapping[str, Any] = investing_cfg["stock-etfs"]
    for cat_name, block in investing_cfg.items():
        if isinstance(block, Mapping) and sym in (block.get("tickers") or []):
            matched_cat = str(cat_name)
            cat_block = block
            break
    return matched_cat, cat_block


def resolve_tightest_stop_distance(
    ticker: str,
    trend_rules: Iterable[str],
    investing_strategies: Optional[Mapping[str, Any]] = None,
) -> Optional[float]:
    """
    Returns `min(1.0 - stop_loss)` across active bands (`0.0 < stop_loss < 1.0`,
    `percent_of_portfolio > 0`) for normalized trend rules in `{'MA', 'SMA', 'MMA'}`,
    or `None` when `ticker` is `'BIL'`/`'CASH'` or only `'none'` (Buy & Hold) is active.
    """
    sym = (ticker or "").strip().upper()
    if not sym:
        raise ValueError("Ticker symbol cannot be empty.")
    if sym in ("BIL", "CASH"):
        return None

    active_trend_rules = {
        normalize_trend_rule(raw_rule, strict=False) for raw_rule in (trend_rules or ())
    } & {"MA", "SMA", "MMA"}
    if not active_trend_rules:
        return None

    _matched_cat, cat_block = resolve_investing_category_block(
        sym,
        investing_strategies=investing_strategies,
    )
    rule_to_strat_key = {
        "MA": STRATEGY_MA,
        "SMA": STRATEGY_EXCESS_RETURN_SMA,
        "MMA": STRATEGY_EXCESS_RETURN_MMA,
    }
    distances: List[float] = []
    for rule_code in sorted(active_trend_rules):
        bands = cat_block.get(rule_to_strat_key[rule_code])
        if not isinstance(bands, list):
            continue
        for band in bands:
            if not isinstance(band, Mapping):
                continue
            raw_sl = band.get("stop_loss")
            raw_pct = band.get("percent_of_portfolio", 100.0)
            if (
                raw_sl is None
                or isinstance(raw_sl, bool)
                or raw_pct is None
                or isinstance(raw_pct, bool)
            ):
                continue
            sl_val = float(raw_sl)
            pct_val = float(raw_pct)
            if math.isfinite(sl_val) and 0.0 < sl_val < 1.0 and math.isfinite(pct_val) and pct_val > 0.0:
                distances.append(round(1.0 - sl_val, 6))
    return min(distances) if distances else None


def resolve_sleeve_defensive_ticker(
    sleeve: Dict[str, Any],
    active_sweep: str,
    eff_rule: str,
) -> str:
    """
    Resolves the effective defensive sweep ticker for a single sleeve:
      - Buy & Hold (`eff_rule == 'none'`) never enters defensive cash and keeps explicit or `'CASH'`.
      - Trend sleeves (`MA`, `SMA`, `MMA`) honor explicit non-`'CASH'` per-sleeve overrides and
        otherwise resolve unset/`'CASH'` to `active_sweep`.
    """
    raw_def = str(sleeve.get("defensive_ticker") or "").strip().upper()
    if eff_rule == "none":
        return raw_def or "CASH"
    if raw_def and raw_def != "CASH":
        return normalize_defensive_sweep_ticker(raw_def, strict=True)
    return active_sweep
