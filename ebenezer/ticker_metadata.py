"""
Standalone Ticker Metadata Engine & Generator for Ebenezer Money (Issue #7).
Maintains runtime `ticker_metadata.json` under `EBENEZER_DATA_DIR` (seeded from bundled baseline),
provides Morningstar category / quoteType classification (mapping ultrashort bond & money market to "Cash"),
and computes empirical quantitative risk & return profiles directly from SQLite `market_prices`.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date, timedelta
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import numpy as np
import pandas as pd

from ebenezer.config import (
    ASSET_CLASS_BOND,
    ASSET_CLASS_CASH,
    ASSET_CLASS_STOCK,
    BOND_TICKERS,
    CASH_TICKERS,
    DecumulationKeys,
    RECONCILE_STATUS_ACTIVE,
    RECONCILE_STATUS_SUPERSEDED,
    TRADING_DAYS_PER_YEAR,
    TX_TYPE_BUY,
    TX_TYPE_REINVEST_DIV,
    TX_TYPE_SELL,
    TX_TYPE_STOCK_SPLIT,
    VALID_ASSET_CLASSES,
    get_bundle_package_dir,
    get_default_data_dir,
)
from ebenezer.db.connection import get_db_connection
from ebenezer.finance.core import calculate_annualized_volatility
from ebenezer.finance.strategy_config import (
    YAHOO_TICKER_SYNTAX_RE,
    is_cusip_identifier,
    is_synthetic_security_identifier,
    is_yahoo_quotable_ticker,
    validate_public_market_ticker,
)
from ebenezer.progress_tracker import progress_scope, update_progress
from ebenezer.secrets_store import (
    atomic_write_private_text,
    harden_private_file_permissions,
)

logger = logging.getLogger(__name__)

BUNDLED_METADATA_PATH = get_bundle_package_dir() / "data" / "ticker_metadata.json"

# Canonical display asset class strings (aligned with bundled baseline metadata)
CLASS_CASH = "Cash"
CLASS_BOND = "Bond"
CLASS_LT_BOND = "Long-Term Bond"
CLASS_EQUITY = "Equity"
CLASS_STOCK = "Stock"
CLASS_LEV_ETF = "Leveraged ETF"
CLASS_COMMODITY = "Commodity"
CLASS_CURRENCY = "Currency"
CLASS_CRYPTO = "Crypto"
CLASS_REAL_ESTATE = "Real Estate"
CLASS_TECH_EQ = "Tech Equity"
CLASS_VAL_EQ = "Value Equity"
CLASS_YIELD_INDEX = "Yield Index"

YFINANCE_CATEGORY_MAP: Dict[str, str] = {
    # Leveraged & Inverse
    "trading--leveraged equity": CLASS_LEV_ETF,
    "trading--leveraged debt": CLASS_LEV_ETF,
    "trading--inverse equity": CLASS_LEV_ETF,
    "trading--inverse debt": CLASS_LEV_ETF,

    # Cash & Ultrashort Bonds
    "ultrashort bond": CLASS_CASH,
    "money market": CLASS_CASH,

    # Long-Term Treasuries & Fixed Income
    "long government": CLASS_LT_BOND,
    "long-term bond": CLASS_LT_BOND,
    "intermediate government": CLASS_BOND,
    "intermediate core bond": CLASS_BOND,
    "intermediate core-plus bond": CLASS_BOND,
    "corporate bond": CLASS_BOND,
    "high yield bond": CLASS_BOND,
    "short government": CLASS_BOND,
    "multisector bond": CLASS_BOND,
    "target maturity": CLASS_BOND,
    "convertibles": CLASS_BOND,
    "bank loan": CLASS_BOND,

    # Commodities, Currencies, Crypto, Real Estate
    "commodities focused": CLASS_COMMODITY,
    "precious metals": CLASS_COMMODITY,
    "single currency": CLASS_CURRENCY,
    "digital assets": CLASS_CRYPTO,
    "real estate": CLASS_REAL_ESTATE,

    # Sector & Style Equities
    "technology": CLASS_TECH_EQ,
    "large value": CLASS_VAL_EQ,
    "small value": CLASS_VAL_EQ,
    "derivative income": CLASS_EQUITY,
    "communications": CLASS_EQUITY,
    "equity precious metals": CLASS_EQUITY,
}

EXPLICIT_TICKER_MAP: Dict[str, str] = {
    "TQQQ": CLASS_LEV_ETF,
    "QLD": CLASS_LEV_ETF,
    "UPRO": CLASS_LEV_ETF,
    "SSO": CLASS_LEV_ETF,
    "TMF": CLASS_LEV_ETF,
    "IBIT": CLASS_CRYPTO,
    "BIL": CLASS_CASH,
    "SGOV": CLASS_CASH,
    "SHV": CLASS_CASH,
    "BOXX": CLASS_CASH,
    "FLOT": CLASS_CASH,
    "USFR": CLASS_CASH,
    "TFLO": CLASS_CASH,
    "TLT": CLASS_LT_BOND,
    "VGLT": CLASS_LT_BOND,
    "SPTL": CLASS_LT_BOND,
    "BLV": CLASS_LT_BOND,
    "XLRE": CLASS_REAL_ESTATE,
    "GLD": CLASS_COMMODITY,
    "IAU": CLASS_COMMODITY,
    "SLV": CLASS_COMMODITY,
    "PDBC": CLASS_COMMODITY,
    "UUP": CLASS_CURRENCY,
    "FXE": CLASS_CURRENCY,
    "FXY": CLASS_CURRENCY,
    "FXB": CLASS_CURRENCY,
    "SPYM": CLASS_EQUITY,
}


def get_runtime_ticker_metadata_path() -> Path:
    """Returns the path to the active user/runtime ticker_metadata.json file."""
    override = os.environ.get("EBENEZER_TICKER_METADATA_PATH")
    if override:
        return Path(override)
    return get_default_data_dir() / "ticker_metadata.json"


def clean_ticker_desc(desc: str, is_stock: bool = False) -> str:
    """Removes verbose sponsor/fund prefixes and suffixes to produce concise clean display names."""
    if not desc:
        return ""
    cleaned = str(desc).strip()
    if not is_stock:
        cleaned = re.sub(
            r"\b(iShares|Vanguard|SPDR|Portfolio|Core|Index|Fund|ETF|Trust|abrdn|Bloomberg|Invesco|Schwab|Fidelity|First Trust|WisdomTree|Global X|ProShares|VanEck|Direxion|State Street)\b\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\b(ETF|Trust|Fund|Index|Portfolio|Core|Strategy|K-1 Free|Shares)\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:30].strip()


def derive_asset_class(
    ticker: str,
    info: Optional[Dict[str, Any]] = None,
    desc: str = "",
    is_stock: bool = False,
    existing_class: Optional[str] = None,
) -> str:
    """
    Derives canonical display asset class string with Morningstar category mapping.
    Includes a robust non-crashing personal-register safeguard: if unmapped or offline,
    preserves existing metadata class or falls back cleanly without raising exceptions.
    """
    sym = (ticker or "").strip().upper()
    if is_stock:
        return CLASS_STOCK

    if sym.startswith("^"):
        return str(existing_class).strip() if existing_class and str(existing_class).strip() else CLASS_YIELD_INDEX

    if sym in EXPLICIT_TICKER_MAP:
        return EXPLICIT_TICKER_MAP[sym]

    info_dict = info or {}
    cat_raw = str(info_dict.get("category") or "").strip().lower()
    if cat_raw in YFINANCE_CATEGORY_MAP:
        return YFINANCE_CATEGORY_MAP[cat_raw]

    qtype = str(info_dict.get("quoteType") or "").upper()
    if "leveraged" in cat_raw or "inverse" in cat_raw:
        return CLASS_LEV_ETF
    if "ultrashort" in cat_raw or "money market" in cat_raw:
        return CLASS_CASH
    if "long government" in cat_raw or "long-term bond" in cat_raw:
        return CLASS_LT_BOND
    if "bond" in cat_raw or "income" in cat_raw or "treasury" in cat_raw or bool(re.search(r"\bmuni", cat_raw)):
        return CLASS_BOND
    if "commodit" in cat_raw or ("equity" not in cat_raw and ("precious" in cat_raw or "metals" in cat_raw)):
        return CLASS_COMMODITY
    if "currenc" in cat_raw:
        return CLASS_CURRENCY
    if "real estate" in cat_raw or "reit" in cat_raw:
        return CLASS_REAL_ESTATE
    if (
        "tech" in cat_raw
        or "semiconductor" in cat_raw
        or "large growth" in cat_raw
        or "mid-cap growth" in cat_raw
        or "small growth" in cat_raw
    ):
        return CLASS_TECH_EQ
    if "value" in cat_raw or "dividend" in cat_raw:
        return CLASS_VAL_EQ
    if (
        qtype in ["ETF", "MUTUALFUND"]
        or "blend" in cat_raw
        or "stock" in cat_raw
        or "equity" in cat_raw
        or "market" in cat_raw
    ):
        return CLASS_EQUITY
    if qtype == "CRYPTOCURRENCY" or "digital assets" in cat_raw:
        return CLASS_CRYPTO

    # Non-crashing personal-register safeguard
    if existing_class and str(existing_class).strip():
        return str(existing_class).strip()

    if qtype in ("EQUITY", "STOCK"):
        return CLASS_STOCK
    if qtype in ("ETF", "MUTUALFUND"):
        return CLASS_EQUITY

    desc_lower = (desc or "").lower()
    if "treasury" in desc_lower or "bond" in desc_lower:
        return CLASS_BOND
    if "cash" in desc_lower or "bill" in desc_lower or "money market" in desc_lower:
        return CLASS_CASH
    if "etf" in desc_lower or "fund" in desc_lower or "index" in desc_lower:
        return CLASS_EQUITY

    return CLASS_STOCK if is_stock else CLASS_EQUITY


def load_ticker_metadata(metadata_path: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
    """
    Loads active user/runtime ticker metadata from `metadata_path` (defaulting to
    `get_runtime_ticker_metadata_path()`). If missing on disk, seeds from bundled baseline JSON.
    """
    path = Path(metadata_path) if metadata_path is not None else get_runtime_ticker_metadata_path()
    if path.is_symlink():
        raise ValueError(f"Refusing to access symlinked ticker metadata file '{path}'.")
    if path.is_file():
        harden_private_file_permissions(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception as exc:
            logger.warning("Failed to parse ticker metadata at %s: %s; seeding from bundled.", path, exc)

    bundled_data: Dict[str, Dict[str, Any]] = {}
    if BUNDLED_METADATA_PATH.is_file():
        try:
            with open(BUNDLED_METADATA_PATH, "r", encoding="utf-8") as bf:
                bundled_data = json.load(bf)
        except Exception as exc:
            logger.warning("Failed to load bundled ticker metadata: %s", exc)

    try:
        atomic_write_private_text(
            path,
            json.dumps(bundled_data, indent=4),
            symlink_error_cls=ValueError,
            symlink_message=f"Refusing to overwrite symlinked ticker metadata file '{path}'.",
        )
    except OSError as exc:
        logger.warning("Could not persist seeded ticker metadata to %s: %s", path, exc)

    return bundled_data


def save_ticker_metadata(
    metadata: Dict[str, Dict[str, Any]],
    metadata_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Atomically writes ticker metadata dictionary to disk."""
    path = Path(metadata_path) if metadata_path is not None else get_runtime_ticker_metadata_path()
    return atomic_write_private_text(
        path,
        json.dumps(metadata, indent=4),
        symlink_error_cls=ValueError,
        symlink_message=f"Refusing to overwrite symlinked ticker metadata file '{path}'.",
    )


def infer_ticker_asset_class(ticker: str, explicit_class: Optional[str] = None) -> str:
    """Infers canonical asset class (`stock`, `bond`, `cash`) for a security ticker."""
    if explicit_class is not None:
        norm_cls = str(explicit_class).strip().lower()
        if norm_cls in VALID_ASSET_CLASSES:
            return norm_cls
        raise ValueError(
            f"Invalid asset_class '{explicit_class}'. Expected one of {sorted(VALID_ASSET_CLASSES)}"
        )
    sym = (ticker or "").strip().upper()
    if not sym or sym == "CASH":
        return ASSET_CLASS_CASH

    metadata = load_ticker_metadata()
    if sym in metadata and "class" in metadata[sym]:
        meta_cls = str(metadata[sym]["class"]).strip().lower()
        if meta_cls == "cash":
            return ASSET_CLASS_CASH
        if meta_cls in ("bond", "long-term bond", "lt bond"):
            return ASSET_CLASS_BOND
        return ASSET_CLASS_STOCK

    if sym in CASH_TICKERS:
        return ASSET_CLASS_CASH
    if sym in BOND_TICKERS:
        return ASSET_CLASS_BOND
    return ASSET_CLASS_STOCK


def parse_tracked_market_tickers(raw: Any, *, strict: bool = False) -> List[str]:
    """
    Parses and normalizes a comma/whitespace-separated ticker list (or iterable of strings),
    uppercasing symbols and deduplicating while preserving order.
    When `strict=True`, rejects empty lists, `'CASH'`, synthetic `'MD_*'` IDs, 9-character
    CUSIPs, or malformed symbols with `ValueError`.
    """
    if raw is None:
        tokens: List[str] = []
    elif isinstance(raw, str):
        tokens = [tok.strip().upper() for tok in re.split(r"[\s,;]+", raw) if tok.strip()]
    else:
        tokens = []
        for item in raw:
            s = str(item or "").strip().upper()
            if s:
                tokens.append(s)

    deduped = list(dict.fromkeys(tokens))
    if strict:
        if not deduped:
            raise ValueError("tracked_market_tickers must include at least one valid ticker symbol.")
        for sym in deduped:
            validate_public_market_ticker(
                sym,
                field_name="tracked market ticker",
                allow_cash=False,
            )
    return deduped


def compute_ticker_quantitative_profile(
    ticker: str,
    db_path: Optional[Union[str, Path]] = None,
    spy_returns: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """
    Computes quantitative risk and history profile (`vol`, `beta` relative to SPY,
    `max_dd`, `yrs`) directly from Ebenezer Money's SQLite `market_prices` table.
    """
    clean_ticker = (ticker or "").strip().upper()
    if not clean_ticker or clean_ticker == "CASH":
        return {"vol": 0.0, "beta": 0.0, "max_dd": 0.0, "yrs": "N/A"}

    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            """
            SELECT price_date, adj_close
            FROM market_prices
            WHERE ticker = ?
              AND COALESCE(source, 'eod') = 'eod'
            ORDER BY price_date ASC
            """,
            (clean_ticker,),
        ).fetchall()

    if not rows or len(rows) < 2:
        return {"vol": "N/A", "beta": "N/A", "max_dd": "N/A", "yrs": "N/A"}

    dates = [str(r["price_date"]) for r in rows]
    closes = [float(r["adj_close"]) for r in rows]

    try:
        s_date = pd.to_datetime(dates[0])
        e_date = pd.to_datetime(dates[-1])
        yrs = round(float((e_date - s_date).days / 365.25), 1)
    except Exception:
        yrs = "N/A"

    close_s = pd.Series(closes, index=pd.to_datetime(dates), dtype=float)
    if clean_ticker.startswith("^") or bool((close_s <= 0.0).any()):
        return {
            "vol": "N/A",
            "beta": "N/A",
            "max_dd": "N/A",
            "yrs": yrs,
        }

    roll_max = close_s.cummax()
    drawdown = (close_s / roll_max) - 1.0
    max_dd = round(float(drawdown.min()) * 100.0, 1)

    ticker_rets = close_s.pct_change().dropna()

    if spy_returns is None or spy_returns.empty:
        # Load SPY returns from SQLite if not provided
        with get_db_connection(db_path=db_path, write=False) as conn:
            spy_rows = conn.execute(
                """
                SELECT price_date, adj_close
                FROM market_prices
                WHERE ticker = 'SPY'
                  AND COALESCE(source, 'eod') = 'eod'
                ORDER BY price_date ASC
                """
            ).fetchall()
        if spy_rows and len(spy_rows) >= 30:
            spy_dates = [str(r["price_date"]) for r in spy_rows]
            spy_closes = [float(r["adj_close"]) for r in spy_rows]
            spy_s = pd.Series(spy_closes, index=pd.to_datetime(spy_dates), dtype=float)
            spy_returns = spy_s.pct_change().dropna()
        else:
            spy_returns = pd.Series(dtype=float)

    vol: Union[float, str] = "N/A"
    beta: Union[float, str] = "N/A"

    if not spy_returns.empty:
        aligned = pd.concat([ticker_rets, spy_returns], axis=1, keys=["ticker", "spy"], sort=False).dropna()
        if len(aligned) >= 30:
            aligned_closes = close_s.reindex(aligned.index).dropna().to_numpy(dtype=float)
            ann_vol_pct = calculate_annualized_volatility(aligned_closes, TRADING_DAYS_PER_YEAR)
            vol = round(ann_vol_pct, 1)

            cov_matrix = np.cov(aligned["ticker"], aligned["spy"])
            cov = float(cov_matrix[0, 1])
            spy_var = float(cov_matrix[1, 1])
            beta = round(cov / spy_var, 2) if spy_var != 0.0 else 0.0
    elif len(ticker_rets) >= 30:
        ann_vol_pct = calculate_annualized_volatility(close_s.to_numpy(dtype=float), TRADING_DAYS_PER_YEAR)
        vol = round(ann_vol_pct, 1)

    return {
        "vol": vol,
        "beta": beta,
        "max_dd": max_dd,
        "yrs": yrs,
    }


def generate_or_refresh_ticker_metadata(
    db_path: Optional[Union[str, Path]] = None,
    metadata_path: Optional[Union[str, Path]] = None,
    extra_tickers: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Generates and refreshes `ticker_metadata.json` for all public tickers in Ebenezer Money
    (`CORE_BENCHMARK_TICKERS`, active non-superseded register holdings, configured
    `portfolio_sleeves`, `saved_strategies.sleeves_json`, `tracked_market_tickers`, and
    `extra_tickers`), computing quantitative profiles from SQLite `market_prices`.
    """
    from ebenezer.market_data import (
        is_synthetic_or_non_yahoo_symbol,
        collect_needed_market_tickers,
    )

    metadata = load_ticker_metadata(metadata_path=metadata_path)

    with get_db_connection(db_path=db_path, write=False) as conn:
        needed_tickers = collect_needed_market_tickers(conn, extra_tickers=extra_tickers)
        existing_price_tickers = {
            str(r["ticker"]).strip().upper()
            for r in conn.execute(
                "SELECT DISTINCT ticker FROM market_prices WHERE COALESCE(source, 'eod') = 'eod'"
            ).fetchall()
        }

    all_candidate_tickers = needed_tickers | set(metadata.keys())
    tickers_to_process = sorted(
        sym for sym in all_candidate_tickers if not is_synthetic_or_non_yahoo_symbol(sym)
    )

    # Pre-load SPY series once for quantitative calculations
    with get_db_connection(db_path=db_path, write=False) as conn:
        spy_rows = conn.execute(
            """
            SELECT price_date, adj_close
            FROM market_prices
            WHERE ticker = 'SPY'
              AND COALESCE(source, 'eod') = 'eod'
            ORDER BY price_date ASC
            """
        ).fetchall()
    if spy_rows and len(spy_rows) >= 30:
        spy_dates = [str(r["price_date"]) for r in spy_rows]
        spy_closes = [float(r["adj_close"]) for r in spy_rows]
        spy_s = pd.Series(spy_closes, index=pd.to_datetime(spy_dates), dtype=float)
        spy_returns = spy_s.pct_change().dropna()
    else:
        spy_returns = pd.Series(dtype=float)

    total_meta = len(tickers_to_process)
    with progress_scope(
        "ticker_metadata",
        "Updating security profiles…",
        current=0 if total_meta > 0 else None,
        total=total_meta if total_meta > 0 else None,
    ):
        for idx, ticker in enumerate(tickers_to_process, start=1):
            sym = ticker.upper()
            update_progress(
                f"Updating security profiles ({idx:,} of {total_meta:,} tickers · {sym})…",
                current=idx,
                total=total_meta,
                phase="ticker_metadata",
            )
            existing_entry = metadata.get(sym, {})
            existing_class = existing_entry.get("class")
            existing_name = existing_entry.get("name")

            asset_class = derive_asset_class(
                sym,
                info=None,
                desc=existing_name or "",
                is_stock=False,
                existing_class=existing_class,
            )

            display_name = existing_name or clean_ticker_desc(sym, is_stock=(asset_class == CLASS_STOCK))
            if not display_name:
                display_name = sym

            if sym in existing_price_tickers:
                profile = compute_ticker_quantitative_profile(sym, db_path=db_path, spy_returns=spy_returns)
            else:
                profile = {
                    "vol": existing_entry.get("vol", "N/A"),
                    "beta": existing_entry.get("beta", "N/A"),
                    "max_dd": existing_entry.get("max_dd", "N/A"),
                    "yrs": existing_entry.get("yrs", "N/A"),
                }

            metadata[sym] = {
                "name": display_name,
                "class": asset_class,
                "vol": profile.get("vol", "N/A"),
                "beta": profile.get("beta", "N/A"),
                "max_dd": profile.get("max_dd", "N/A"),
                "yrs": profile.get("yrs", "N/A"),
            }

        save_ticker_metadata(metadata, metadata_path=metadata_path)
    return metadata


def compute_sleeves_asset_allocation(sleeves: List[Dict[str, Any]]) -> Dict[str, float]:
    """Computes normalized `stock_pct`, `bond_pct`, and `cash_pct` weights summing strictly to `100.0%` (or `0.0%` when empty)."""
    raw_stock = 0.0
    raw_bond = 0.0
    raw_cash = 0.0
    for s in sleeves:
        w = max(0.0, float(s.get("target_weight_pct", 0.0)))
        if w <= 0.0:
            continue
        cls = infer_ticker_asset_class(str(s.get("ticker", "")).strip().upper())
        if cls == ASSET_CLASS_CASH:
            raw_cash += w
        elif cls == ASSET_CLASS_BOND:
            raw_bond += w
        else:
            raw_stock += w

    tot = raw_stock + raw_bond + raw_cash
    if tot <= 0.0:
        return {
            DecumulationKeys.STOCK_PCT: 0.0,
            DecumulationKeys.BOND_PCT: 0.0,
            DecumulationKeys.CASH_PCT: 0.0,
        }

    s_pct = round((raw_stock / tot) * 100.0, 2)
    b_pct = round((raw_bond / tot) * 100.0, 2)
    c_pct = round((raw_cash / tot) * 100.0, 2)
    residual = round(100.0 - (s_pct + b_pct + c_pct), 2)
    if abs(residual) > 0.0:
        if s_pct >= b_pct and s_pct >= c_pct:
            s_pct = round(max(0.0, s_pct + residual), 2)
        elif b_pct >= c_pct:
            b_pct = round(max(0.0, b_pct + residual), 2)
        else:
            c_pct = round(max(0.0, c_pct + residual), 2)
    return {
        DecumulationKeys.STOCK_PCT: s_pct,
        DecumulationKeys.BOND_PCT: b_pct,
        DecumulationKeys.CASH_PCT: c_pct,
    }


_CANONICAL_SPLIT_RATIOS: Tuple[float, ...] = (
    1.25,
    4.0 / 3.0,
    1.5,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    10.0,
    15.0,
    20.0,
    25.0,
    50.0,
    0.5,
    1.0 / 3.0,
    0.25,
    0.2,
    0.1,
    0.05,
)


def match_canonical_split_ratio(raw_k: float, *, rel_tol: float = 0.10) -> Optional[float]:
    """Matches an observed overnight price-jump ratio `raw_k` against canonical stock-split ratios."""
    if not math.isfinite(raw_k) or raw_k <= 0.0:
        return None
    if 0.85 <= raw_k <= 1.18:
        return None
    best_r: Optional[float] = None
    best_err = rel_tol
    for cand in _CANONICAL_SPLIT_RATIOS:
        err = abs(raw_k / cand - 1.0)
        if err <= best_err:
            best_err = err
            best_r = cand
    return best_r


_match_canonical_split_ratio = match_canonical_split_ratio


@dataclass(frozen=True)
class SplitValuationContext:
    """
    Canonical ticker-and-account-aware split adjustment context (`DRY-09`, `MF-07`, `MF-27`),
    shared across `compute_account_ledgers`, `get_market_strip_quotes`, `compute_portfolio_buckets`,
    `compute_net_worth_history`, `_compute_planned_reconcile_adjustments`, and `actual_returns_engine`.
    """

    has_any_splits: bool
    reg_splits_by_key: Mapping[Tuple[int, str], Tuple[Tuple[str, float], ...]]
    mp_verified_splits: Mapping[Tuple[int, str], Sequence[Tuple[str, float]]]
    sym_reg_splits: Mapping[str, Tuple[Tuple[str, float], ...]]
    mp_verified_by_sym: Mapping[str, Tuple[Tuple[str, float], ...]] = field(default_factory=dict)


SPLIT_VALUATION_SQL_COLS = (
    "account_id, posted_date, tx_type, amount, ticker, shares_delta, price_per_share, cost_basis_delta, fee"
)
SPLIT_VALUATION_REQUIRED_KEYS = frozenset(
    {"account_id", "tx_type", "amount", "ticker", "shares_delta", "price_per_share"}
)


def _row_posted_date_iso(r: Mapping[str, Any]) -> str:
    if isinstance(r, dict):
        return str(r.get("posted_date") or r.get("p_date") or "")[:10]
    keys = r.keys()
    if "posted_date" in keys and r["posted_date"]:
        return str(r["posted_date"])[:10]
    if "p_date" in keys and r["p_date"]:
        return str(r["p_date"])[:10]
    return ""


def _row_opt_str(r: Mapping[str, Any], col: str, default: str = "") -> str:
    if isinstance(r, dict):
        return str(r.get(col) or default)
    return str(r[col] or default) if col in r.keys() else default


def _extract_market_trade_px_for_split_inference(r: Mapping[str, Any]) -> Optional[float]:
    """
    Extracts an execution unit price strictly from market trade rows (`buy`, `sell`, `reinvest_div`,
    or `qcd`/`rmd` share transfers with explicit `price_per_share > 0`), never from synthetic
    `opening` `shares_in` carryover basis rows.
    """
    tx_t = _row_opt_str(r, "tx_type").strip().lower()
    cat = _row_opt_str(r, "category").strip().lower()
    if cat == "opening":
        return None
    pps = float(r["price_per_share"] or 0.0)
    sh_abs = abs(float(r["shares_delta"] or 0.0))
    fee = (
        max(0.0, float(r["fee"] or 0.0))
        if ("fee" in r if isinstance(r, dict) else "fee" in r.keys())
        else 0.0
    )
    amt = float(r["amount"] or 0.0)
    if tx_t in (TX_TYPE_BUY, TX_TYPE_SELL, TX_TYPE_REINVEST_DIV):
        if math.isfinite(pps) and pps > 0.0:
            return pps
        if sh_abs > 1e-9:
            if tx_t in (TX_TYPE_BUY, TX_TYPE_REINVEST_DIV) and abs(amt) > fee:
                return (abs(amt) - fee) / sh_abs
            if tx_t == TX_TYPE_SELL and abs(amt) > 0.0:
                return (abs(amt) + fee) / sh_abs
    elif cat in ("qcd", "rmd") and math.isfinite(pps) and pps > 0.0:
        return pps
    return None


def _compute_split_maps_from_mp(
    active_share_rows: Sequence[Mapping[str, Any]],
    mp_dates_by_sym: Mapping[str, Sequence[str]],
    mp_closes_by_sym: Mapping[str, Sequence[float]],
) -> Tuple[
    Dict[Tuple[int, str], Tuple[Tuple[str, float], ...]],
    Dict[str, Tuple[Tuple[str, float], ...]],
    Dict[Tuple[int, str], List[Tuple[str, float]]],
    Dict[str, Tuple[Tuple[str, float], ...]],
]:
    running_sh: Dict[Tuple[int, str], float] = {}
    latest_reg_px: Dict[Tuple[int, str], float] = {}
    reg_merged: Dict[Tuple[int, str], Dict[str, float]] = {}
    sym_merged: Dict[str, Dict[str, float]] = {}
    sym_pre_px_by_dt: Dict[Tuple[str, str], float] = {}
    all_aids_by_sym: Dict[str, Set[int]] = {}
    open_lot_trades: Dict[Tuple[int, str], List[Tuple[str, float]]] = {}
    closed_lots_by_sym: Dict[str, List[Tuple[List[Tuple[str, float]], str]]] = {}
    unsplit_trades_by_sym: Dict[str, List[Tuple[str, float]]] = {}

    for r in active_share_rows:
        sym = str(r["ticker"] or "").strip().upper()
        if not sym or sym == "CASH":
            continue
        aid = int(r["account_id"])
        all_aids_by_sym.setdefault(sym, set()).add(aid)
        p_dt = _row_posted_date_iso(r)
        tx_t = _row_opt_str(r, "tx_type").strip().lower()
        sh_d = float(r["shares_delta"] or 0.0)
        key = (aid, sym)
        pre_sh = running_sh.get(key, 0.0)

        if tx_t == TX_TYPE_STOCK_SPLIT:
            post_sh = pre_sh + sh_d
            if pre_sh > 1e-9 and post_sh > 1e-9 and abs(sh_d) > 1e-12:
                ratio = post_sh / pre_sh
                if abs(ratio - 1.0) > 1e-6:
                    by_dt = reg_merged.setdefault(key, {})
                    by_dt[p_dt] = by_dt.get(p_dt, 1.0) * ratio
                    sym_merged.setdefault(sym, {})[p_dt] = by_dt[p_dt]
                    if key in latest_reg_px and (sym, p_dt) not in sym_pre_px_by_dt:
                        sym_pre_px_by_dt[(sym, p_dt)] = latest_reg_px[key]
            running_sh[key] = max(0.0, post_sh)
            continue

        px_r = float(r["price_per_share"] or 0.0)
        if px_r <= 0.0 and abs(sh_d) > 1e-9:
            amt_abs = abs(float(r["amount"] or 0.0))
            if amt_abs > 0.0:
                px_r = amt_abs / abs(sh_d)
        if px_r > 0.0:
            latest_reg_px[key] = px_r

        mkt_trade_px = _extract_market_trade_px_for_split_inference(r)
        if mkt_trade_px is not None and mkt_trade_px > 0.0 and p_dt:
            open_lot_trades.setdefault(key, []).append((p_dt, mkt_trade_px))
            unsplit_trades_by_sym.setdefault(sym, []).append((p_dt, mkt_trade_px))

        if abs(sh_d) > 1e-12:
            new_sh = max(0.0, pre_sh + sh_d)
            running_sh[key] = new_sh
            if pre_sh > 1e-8 and new_sh <= 1e-8:
                lot_tr = open_lot_trades.pop(key, [])
                if lot_tr and p_dt:
                    closed_lots_by_sym.setdefault(sym, []).append((lot_tr, p_dt))

    verified_sym_map: Dict[str, List[Tuple[str, float]]] = {}

    for sym, dt_map in sym_merged.items():
        dts = mp_dates_by_sym.get(sym)
        cls = mp_closes_by_sym.get(sym)
        if not dts or not cls:
            continue
        max_mp_dt = str(dts[-1])[:10]
        kept_sym: List[Tuple[str, float]] = []
        for sp_dt in sorted(dt_map.keys()):
            if sp_dt > max_mp_dt:
                continue
            sp_ratio = dt_map[sp_dt]
            pre_reg_px = sym_pre_px_by_dt.get((sym, sp_dt))
            idx_after = bisect_left(dts, sp_dt)
            idx_before = idx_after - 1

            is_backward_adjusted = False
            if idx_before >= 0 and idx_after < len(cls):
                px_before = float(cls[idx_before])
                px_after = float(cls[idx_after])
                if px_before > 0.0 and px_after > 0.0:
                    is_backward_adjusted = abs(px_after / px_before - 1.0) < abs(
                        (px_after * sp_ratio) / px_before - 1.0
                    )
            elif idx_before >= 0 and pre_reg_px is not None and pre_reg_px > 0.0:
                px_before = float(cls[idx_before])
                if px_before > 0.0:
                    is_backward_adjusted = abs((px_before * sp_ratio) / pre_reg_px - 1.0) < abs(
                        px_before / pre_reg_px - 1.0
                    )
            elif idx_after < len(cls) and pre_reg_px is not None and pre_reg_px > 0.0:
                px_after = float(cls[idx_after])
                if px_after > 0.0:
                    is_backward_adjusted = abs((px_after * sp_ratio) / pre_reg_px - 1.0) < abs(
                        px_after / pre_reg_px - 1.0
                    )

            if is_backward_adjusted:
                kept_sym.append((sp_dt, sp_ratio))
        if kept_sym:
            verified_sym_map[sym] = kept_sym

    for sym, lots in closed_lots_by_sym.items():
        dts = mp_dates_by_sym.get(sym)
        cls = mp_closes_by_sym.get(sym)
        if not dts or not cls:
            continue
        max_mp_dt = str(dts[-1])[:10]
        has_open_unsplit = any(
            running_sh.get((a_chk, sym), 0.0) > 1e-8 and (a_chk, sym) not in reg_merged
            for a_chk in all_aids_by_sym.get(sym, ())
        )
        if has_open_unsplit:
            continue
        existing_sym_splits = list(verified_sym_map.get(sym, []))

        def _existing_factor_at(eval_d: str) -> float:
            f_val = 1.0
            for s_d, s_r in existing_sym_splits:
                if eval_d < s_d:
                    f_val *= s_r
            return f_val

        inferred_by_close_dt: Dict[str, float] = {}
        for lot_trades, close_dt in lots:
            matched_ratios: List[float] = []
            all_consistent = True
            for tr_dt, tr_px in lot_trades:
                idx_m = bisect_right(dts, tr_dt) - 1
                if idx_m < 0:
                    idx_m = 0
                mp_dt = str(dts[idx_m])[:10]
                try:
                    day_gap = abs((date.fromisoformat(tr_dt) - date.fromisoformat(mp_dt)).days)
                except ValueError:
                    day_gap = 999
                if day_gap > 5:
                    continue
                adj_mp_px = float(cls[idx_m]) * _existing_factor_at(tr_dt)
                if adj_mp_px <= 0.0:
                    continue
                cand_r = _match_canonical_split_ratio(tr_px / adj_mp_px)
                if cand_r is None:
                    all_consistent = False
                    break
                matched_ratios.append(cand_r)
            if all_consistent and matched_ratios and len(set(matched_ratios)) == 1:
                r_inf = matched_ratios[0]
                try:
                    inf_sp_dt = (date.fromisoformat(close_dt) + timedelta(days=1)).isoformat()
                except ValueError:
                    continue
                inferred_by_close_dt[inf_sp_dt] = r_inf

        if inferred_by_close_dt:
            distinct_ratios = set(inferred_by_close_dt.values())
            if len(distinct_ratios) == 1:
                only_r = next(iter(distinct_ratios))
                latest_inf_dt = max(inferred_by_close_dt.keys())
                conflict = False
                for tr_dt, tr_px in unsplit_trades_by_sym.get(sym, ()):
                    if tr_dt >= latest_inf_dt:
                        idx_m = bisect_right(dts, tr_dt) - 1
                        if idx_m >= 0:
                            adj_mp_px = float(cls[idx_m]) * _existing_factor_at(tr_dt)
                            if adj_mp_px > 0.0 and _match_canonical_split_ratio(tr_px / adj_mp_px) == only_r:
                                conflict = True
                                break
                if not conflict:
                    existing_sym_splits.append((latest_inf_dt, only_r))
                    existing_sym_splits.sort(key=lambda x: x[0])
                    verified_sym_map[sym] = existing_sym_splits

    reg_out = {
        k: tuple((dt_k, d_map[dt_k]) for dt_k in sorted(d_map.keys()))
        for k, d_map in reg_merged.items()
    }
    sym_out = {
        s: tuple((dt_k, d_map[dt_k]) for dt_k in sorted(d_map.keys()))
        for s, d_map in sym_merged.items()
    }
    mp_by_sym_out = {s: tuple(v_list) for s, v_list in verified_sym_map.items() if v_list}
    mp_by_key_out: Dict[Tuple[int, str], List[Tuple[str, float]]] = {}
    for sym, v_list in verified_sym_map.items():
        if not v_list:
            continue
        for aid in all_aids_by_sym.get(sym, ()):
            mp_by_key_out[(aid, sym)] = list(v_list)
        mp_by_key_out[(0, sym)] = list(v_list)
    return reg_out, sym_out, mp_by_key_out, mp_by_sym_out


def build_post_date_split_adjustments(
    tx_rows: Sequence[Mapping[str, Any]],
    mp_dates_by_sym: Mapping[str, Sequence[str]],
    mp_closes_by_sym: Mapping[str, Sequence[float]],
) -> Dict[Tuple[int, str], List[Tuple[str, float]]]:
    """
    Compatibility wrapper delegating backward-adjusted `market_prices` split detection
    directly to `_compute_split_maps_from_mp` (`DRY-09`, `MF-07`).
    """
    _, _, mp_by_key_out, _ = _compute_split_maps_from_mp(
        tx_rows, mp_dates_by_sym, mp_closes_by_sym
    )
    return mp_by_key_out


def lookup_post_date_split_factor(
    split_adjustments: Mapping[Tuple[int, str], Sequence[Tuple[str, float]]],
    account_id: int,
    ticker: str,
    eval_date_iso: str,
) -> float:
    """
    Returns the cumulative post-`eval_date_iso` split factor (`1.0` when none apply) for
    `(account_id, ticker)` (falling back to ticker-level `(0, ticker)`).
    """
    sym = str(ticker).upper()
    entries = split_adjustments.get((int(account_id), sym)) or split_adjustments.get((0, sym))
    if not entries:
        return 1.0
    factor = 1.0
    for sp_dt, sp_ratio in entries:
        if eval_date_iso < sp_dt:
            factor *= sp_ratio
    return factor


def build_split_valuation_context(
    conn: sqlite3.Connection,
    tx_rows: Sequence[Mapping[str, Any]],
    tickers: Sequence[str],
    *,
    cutoff_date: Optional[str] = None,
) -> SplitValuationContext:
    """
    Builds a `SplitValuationContext` over active `tx_rows` (optionally bounded to
    `SUBSTR(posted_date, 1, 10) <= cutoff_date`) and `market_prices` for `tickers`.
    Executes zero SQL queries when neither `stock_split` rows nor closed pre-split lots exist.
    """
    if tx_rows:
        sample_keys = set(tx_rows[0].keys())
        missing_keys = SPLIT_VALUATION_REQUIRED_KEYS - sample_keys
        if missing_keys or ("posted_date" not in sample_keys and "p_date" not in sample_keys):
            raise ValueError(
                f"build_split_valuation_context tx_rows missing required columns: {sorted(missing_keys)}"
            )
    eff_cutoff = str(cutoff_date)[:10] if cutoff_date else ""
    active_share_rows: List[Mapping[str, Any]] = []
    target_syms = {
        str(t).strip().upper()
        for t in tickers
        if str(t).strip() and str(t).strip().upper() != "CASH"
    }
    split_syms: Set[str] = set()
    running_sh_scan: Dict[Tuple[int, str], float] = {}
    priced_trade_keys: Set[Tuple[int, str]] = set()
    closed_priced_syms: Set[str] = set()

    for r in tx_rows:
        rec_st = _row_opt_str(r, "reconcile_status", RECONCILE_STATUS_ACTIVE).strip().lower()
        if rec_st == RECONCILE_STATUS_SUPERSEDED:
            continue
        p_dt = _row_posted_date_iso(r)
        if eff_cutoff and p_dt > eff_cutoff:
            continue
        sym = str(r["ticker"] or "").strip().upper()
        if not sym or sym == "CASH":
            continue
        if target_syms and sym not in target_syms:
            continue
        active_share_rows.append(r)
        aid = int(r["account_id"])
        tx_t = _row_opt_str(r, "tx_type").strip().lower()
        sh_d = float(r["shares_delta"] or 0.0)
        key = (aid, sym)
        pre_s = running_sh_scan.get(key, 0.0)
        if tx_t == TX_TYPE_STOCK_SPLIT:
            split_syms.add(sym)
            running_sh_scan[key] = max(0.0, pre_s + sh_d)
        else:
            if _extract_market_trade_px_for_split_inference(r) is not None:
                priced_trade_keys.add(key)
            if abs(sh_d) > 1e-12:
                post_s = max(0.0, pre_s + sh_d)
                running_sh_scan[key] = post_s
                if pre_s > 1e-8 and post_s <= 1e-8 and key in priced_trade_keys:
                    closed_priced_syms.add(sym)

    candidate_mp_syms = sorted(split_syms | closed_priced_syms)
    if not candidate_mp_syms:
        return SplitValuationContext(False, {}, {}, {}, {})

    ph = ",".join("?" for _ in candidate_mp_syms)
    mp_rows = conn.execute(
        f"""
        SELECT ticker, price_date, close_price
        FROM market_prices
        WHERE ticker IN ({ph})
          AND close_price > 0.0
        ORDER BY ticker ASC, price_date ASC
        """,
        candidate_mp_syms,
    ).fetchall()
    mp_dates: Dict[str, List[str]] = {}
    mp_closes: Dict[str, List[float]] = {}
    for mr in mp_rows:
        ms = str(mr["ticker"]).strip().upper()
        mp_dates.setdefault(ms, []).append(str(mr["price_date"])[:10])
        mp_closes.setdefault(ms, []).append(float(mr["close_price"]))

    reg_out, sym_out, mp_by_key_out, mp_by_sym_out = _compute_split_maps_from_mp(
        active_share_rows, mp_dates, mp_closes
    )
    has_any = bool(reg_out or sym_out or mp_by_sym_out)
    if not has_any:
        return SplitValuationContext(False, {}, {}, {}, {})
    return SplitValuationContext(True, reg_out, mp_by_key_out, sym_out, mp_by_sym_out)


def _cum_reg_split_factor(
    entries: Sequence[Tuple[str, float]],
    eval_date_iso: str,
) -> float:
    factor = 1.0
    for sp_dt, sp_ratio in entries:
        if sp_dt <= eval_date_iso:
            factor *= sp_ratio
    return factor


def scale_quote_for_register_splits(
    split_ctx: SplitValuationContext,
    account_id: int,
    ticker: str,
    raw_price: float,
    quote_date_iso: str,
    shares_cutoff_iso: str,
    *,
    from_market_prices: bool = True,
) -> float:
    """
    Canonical split-adjusted unit price helper (`DRY-09`, `MF-07`, `MF-27`):
      1. Restores any backward-adjusted `market_prices` split factor after `quote_date_iso`
         (using ticker-level `mp_verified_by_sym[sym]`) to obtain the true unsplit price on `quote_date_iso`.
      2. Scales by `cum_reg_split(quote_date_iso) / cum_reg_split(shares_cutoff_iso)` so the returned
         unit price matches share counts as of `shares_cutoff_iso` (or current post-split quote basis
         when `account_id == 0` in `get_market_strip_quotes`).
    """
    if not split_ctx.has_any_splits or raw_price <= 0.0:
        return raw_price
    sym = str(ticker or "").strip().upper()
    if not sym or sym == "CASH":
        return raw_price
    q_dt = str(quote_date_iso or "")[:10] or shares_cutoff_iso
    s_dt = str(shares_cutoff_iso or "")[:10] or q_dt

    unsplit_px = float(raw_price)
    if from_market_prices:
        sym_mp_entries = split_ctx.mp_verified_by_sym.get(sym)
        if sym_mp_entries:
            for sp_dt, sp_ratio in sym_mp_entries:
                if q_dt < sp_dt:
                    unsplit_px *= sp_ratio
        else:
            unsplit_px *= lookup_post_date_split_factor(
                split_ctx.mp_verified_splits, int(account_id), sym, q_dt
            )

    aid_int = int(account_id)
    reg_entries = (
        split_ctx.reg_splits_by_key.get((aid_int, sym)) if aid_int > 0 else None
    )
    if not reg_entries:
        reg_entries = split_ctx.sym_reg_splits.get(sym, ())
    if not reg_entries:
        return unsplit_px
    c_quote = _cum_reg_split_factor(reg_entries, q_dt)
    c_cutoff = _cum_reg_split_factor(reg_entries, s_dt)
    if c_cutoff <= 1e-12:
        return unsplit_px
    return unsplit_px * (c_quote / c_cutoff)


__all__ = [
    "BUNDLED_METADATA_PATH",
    "CLASS_BOND",
    "CLASS_CASH",
    "CLASS_COMMODITY",
    "CLASS_CRYPTO",
    "CLASS_CURRENCY",
    "CLASS_EQUITY",
    "CLASS_LEV_ETF",
    "CLASS_LT_BOND",
    "CLASS_REAL_ESTATE",
    "CLASS_STOCK",
    "CLASS_TECH_EQ",
    "CLASS_VAL_EQ",
    "CLASS_YIELD_INDEX",
    "EXPLICIT_TICKER_MAP",
    "SPLIT_VALUATION_REQUIRED_KEYS",
    "SPLIT_VALUATION_SQL_COLS",
    "SplitValuationContext",
    "YAHOO_TICKER_SYNTAX_RE",
    "YFINANCE_CATEGORY_MAP",
    "build_post_date_split_adjustments",
    "build_split_valuation_context",
    "clean_ticker_desc",
    "compute_sleeves_asset_allocation",
    "compute_ticker_quantitative_profile",
    "derive_asset_class",
    "generate_or_refresh_ticker_metadata",
    "get_runtime_ticker_metadata_path",
    "infer_ticker_asset_class",
    "is_cusip_identifier",
    "is_synthetic_security_identifier",
    "is_yahoo_quotable_ticker",
    "load_ticker_metadata",
    "lookup_post_date_split_factor",
    "match_canonical_split_ratio",
    "parse_tracked_market_tickers",
    "save_ticker_metadata",
    "scale_quote_for_register_splits",
]
