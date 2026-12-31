"""
Lossless `ebenezer_backup_v1` Backup Serialization, Merge & Archive Import.
"""

import json
import logging
import math
import numbers
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

from ebenezer.canonical_import import CanonicalStatementBatch
from ebenezer.text_keys import normalize_display_text, normalize_text_key
from ebenezer.progress_tracker import ProgressThrottler, progress_scope, update_progress
from ebenezer.config import (
    APP_VERSION, CALC_MAX_INFLATION_RATE, CALC_MIN_INFLATION_RATE,
    CANONICAL_SEED_CATEGORY_MAP, CAPEX_FUNDING_QCD,
    DEFAULT_TRACKED_MARKET_TICKERS, DecumulationKeys,
    ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES, ENTRY_SOURCE_DOWNLOADED, FALLBACK_RISK_FREE_RATE,
    INVESTMENT_ACCOUNT_TYPES, MARKET_PRICE_SOURCE_ARCHIVE_SPOT, PRIMARY_PORTFOLIO_ID,
    RECONCILE_STATUS_ACTIVE, RECONCILE_STATUS_SUPERSEDED, TX_TYPE_CASH_OUT,
    VALID_ACCOUNT_TYPES,
)
from ebenezer.finance.strategy_config import (
    normalize_defensive_sweep_ticker,
    normalize_portfolio_strategy_source,
)
from ebenezer.ticker_metadata import parse_tracked_market_tickers
from ebenezer.db.categories_and_payees import (
    PRESERVED_RETIREMENT_UNLINK_CATEGORIES,
    ensure_all_observed_categories_in_rules_in_conn,
    is_untouched_seed_category_rule_row,
    normalize_category_key,
    normalize_unlinked_transfer_fields,
    validate_security_account_types,
)
from ebenezer.db.connection import (
    compute_legacy_raw_statement_fingerprints, compute_raw_statement_fingerprint,
    compute_transaction_fingerprint, detach_linked_capex_items_in_conn,
    get_active_user_timezone, get_db_connection,
    init_database, seed_canonical_categories_in_conn, seed_primary_portfolio,
    utc_now_iso, validate_capex_funding_account_in_conn,
)
from ebenezer.finance.date_utils import user_today, validate_user_timezone
from ebenezer.finance.decumulation_models import normalize_retirement_planning_mode
from ebenezer.db.profile_and_quotes import (
    GUARDRAIL_PROFILE_SPECS, fetch_recent_spot_bars_by_ticker,
    normalize_intraday_poll_interval,
    validate_gdrive_sync_path, validate_guardrail_float,
)
from ebenezer.db.backup_validators import (
    BACKUP_SCHEMA_MIGRATORS,
    BACKUP_SCHEMA_VERSION,
    CURRENT_BACKUP_SCHEMA_REVISION,
    build_backup_canonical_batch,
    migrate_backup_dict,
    normalize_backup_market_poll_interval,
    normalize_backup_portfolios,
    normalize_backup_spot_prices,
    normalize_backup_tables_and_selective_accounts,
    parse_merge_optional_int,
    parse_strict_json_str,
    validate_backup_account_row,
    validate_backup_capex_row,
    validate_backup_category_rule_row,
    validate_backup_iso_date_field,
    validate_backup_payee_rule_row,
    validate_backup_portfolio_sleeves_table,
    validate_backup_report_config_row,
    validate_backup_saved_strategy_row,
    validate_backup_user_profile_row,
    validate_split_counterpart_links,
)
from ebenezer.db.transactions import validate_and_normalize_splits
from ebenezer.market_data import (
    ensure_market_data_seeded, get_historical_tb3ms_rf_by_month, get_offline_eod_bundle,
    is_offline_market_mode, is_synthetic_or_non_yahoo_symbol, lookup_rf_rate,
    query_backfill_and_min_tx_by_ticker, query_eod_coverage_by_ticker,
    ticker_has_complete_eod_history, try_seed_register_tickers, yahoo_live_requests_allowed,
)
from ebenezer.moneydance_import import convert_moneydance_to_backup_dict, is_moneydance_json_dict

logger = logging.getLogger(__name__)

def upsert_archive_spot_prices_in_conn(
    conn: sqlite3.Connection,
    spot_prices: Iterable[Tuple[str, str, float]],
) -> int:
    """
    Deduplicates `(ticker, price_date, price)` spot quotes (last-wins per `(ticker, price_date)`)
    and inserts them into `market_prices` with `source = 'archive_spot'` using `INSERT OR IGNORE`
    so existing empirical EOD OHLC bars or earlier priority entries are never overwritten.
    """
    deduped: Dict[Tuple[str, str], float] = {}
    for item in spot_prices:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError("Each spot_prices item must be a (ticker, price_date, price) triple.")
        raw_sym, raw_dt, raw_price = item
        sym = str(raw_sym or "").strip().upper()
        dt_str = str(raw_dt or "").strip()[:10]
        if not sym or not dt_str:
            continue
        if isinstance(raw_price, bool) or not isinstance(raw_price, numbers.Real):
            raise ValueError(f"Invalid spot price {raw_price!r} for {sym} on {dt_str}.")
        price_val = float(raw_price)
        if not math.isfinite(price_val) or price_val <= 0.0:
            continue
        deduped[(sym, dt_str)] = price_val

    if not deduped:
        return 0


    offline_bundle = get_offline_eod_bundle()
    rf_by_month = (
        offline_bundle.get("rf_by_month", {})
        if offline_bundle is not None
        else get_historical_tb3ms_rf_by_month()
    )
    fallback_rf = (
        float(rf_by_month[max(rf_by_month.keys())])
        if rf_by_month
        else FALLBACK_RISK_FREE_RATE
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO market_prices (
            ticker, price_date, open_price, close_price, adj_close, rf_rate, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                sym,
                dt_str,
                price_v,
                price_v,
                price_v,
                round(lookup_rf_rate(dt_str, rf_by_month, fallback_rf), 5),
                MARKET_PRICE_SOURCE_ARCHIVE_SPOT,
            )
            for (sym, dt_str), price_v in sorted(deduped.items())
        ],
    )
    return len(deduped)


BACKUP_EXPORT_TABLES = (
    "system_state",
    "user_profile",
    "portfolios",
    "accounts",
    "transactions",
    "transaction_splits",
    "capex_items",
    "portfolio_sleeves",
    "saved_strategies",
    "category_rules",
    "payee_rules",
    "report_configs",
)


def export_backup_dict(db_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Exports all mutable SQLite tables (plus compact `spot_prices` when active
    open holdings go beyond bundled EOD history) into a lossless `ebenezer_backup_v1` JSON dictionary.
    """
    init_database(db_path=db_path)
    tables_out: Dict[str, List[Dict[str, Any]]] = {}
    spot_prices_out: List[List[Any]] = []
    with get_db_connection(db_path=db_path, write=False) as conn:
        for tbl in BACKUP_EXPORT_TABLES:
            if tbl == "category_rules":
                order_col = "category_key ASC"
            elif tbl == "payee_rules":
                order_col = "match_pattern ASC"
            elif tbl == "portfolios":
                order_col = "sort_order ASC, id ASC"
            elif tbl == "report_configs":
                order_col = "sort_order ASC, report_id ASC"
            else:
                order_col = "id ASC"
            rows = conn.execute(f"SELECT * FROM {tbl} ORDER BY {order_col}").fetchall()
            row_dicts = [dict(r) for r in rows]
            if tbl == "system_state":
                for row_d in row_dicts:
                    row_d.pop("created_via_mcp", None)
            tables_out[tbl] = row_dicts

        open_syms = sorted(
            {
                str(r["ticker"]).strip().upper()
                for r in conn.execute(
                    """
                    SELECT ticker
                    FROM transactions
                    WHERE ticker != ''
                      AND ticker != 'CASH'
                      AND COALESCE(reconcile_status, 'active') != 'superseded'
                    GROUP BY account_id, ticker
                    HAVING ABS(SUM(shares_delta)) > 0.000001
                    """
                ).fetchall()
            }
        )
        if open_syms:
            latest_bars_by_sym = fetch_recent_spot_bars_by_ticker(
                conn,
                open_syms,
                limit_per_ticker=1,
            )
            for sym_q in open_syms:
                sym_bars = latest_bars_by_sym.get(sym_q)
                if sym_bars:
                    latest_r = sym_bars[0]
                    spot_prices_out.append(
                        [sym_q, str(latest_r["price_date"]), float(latest_r["adj_close"])]
                    )

        backfill_status_out = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM market_ticker_backfill_status ORDER BY ticker ASC"
            ).fetchall()
        ]

    out: Dict[str, Any] = {
        "schema": BACKUP_SCHEMA_VERSION,
        "backup_schema_revision": CURRENT_BACKUP_SCHEMA_REVISION,
        "app_version": APP_VERSION,
        "exported_at": utc_now_iso(),
        "tables": tables_out,
    }
    if spot_prices_out:
        out["spot_prices"] = spot_prices_out
    if backfill_status_out:
        out["market_ticker_backfill_status"] = backfill_status_out
    return out



def _disambiguate_backup_tx_fingerprint(
    draft: Any,
    seen_fps: Set[str],
    *,
    account_id_override: Optional[int] = None,
) -> Tuple[str, str, int]:
    """
    Computes a batch-unique transaction fingerprint (appending `#split-N` to `external_id` on
    same-batch collisions), adds it to `seen_fps`, and returns `(fp, ext_candidate, dup_seq)`.
    """
    eff_aid = int(account_id_override if account_id_override is not None else (draft.account_id or 0))
    base_ext = str(draft.external_id or "")
    ext_cand = base_ext
    dup_seq = 1
    while True:
        fp = compute_transaction_fingerprint(
            account_id=eff_aid,
            posted_date=draft.posted_date,
            amount=draft.amount,
            payee=draft.payee,
            external_id=ext_cand,
            tx_type=str(draft.tx_type or ""),
            ticker=draft.ticker,
            shares_delta=draft.shares_delta,
        )
        if fp not in seen_fps:
            break
        dup_seq += 1
        ext_cand = f"{base_ext}#split-{dup_seq}"
    seen_fps.add(fp)
    return fp, ext_cand, dup_seq


def _merge_category_rules_into_conn(
    conn: sqlite3.Connection,
    raw_category_rules: Any,
    now: str,
) -> Set[str]:
    """Merges validated `category_rules` rows into `conn`, upgrading untouched starter seeds while preserving customized rows."""
    existing_rows = {
        str(r["category_key"]).strip().lower(): dict(r)
        for r in conn.execute("SELECT * FROM category_rules").fetchall()
    }
    for cr_i, cr in enumerate(raw_category_rules or []):
        if not isinstance(cr, dict):
            raise ValueError(f"Row {cr_i + 1} in 'category_rules' must be a JSON object.")
        val_cr = validate_backup_category_rule_row(cr, cr_i + 1)
        ck = val_cr["category_key"]
        prev_r = existing_rows.get(ck)
        if prev_r is None:
            conn.execute(
                "INSERT INTO category_rules (category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version, updated_at) VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                (ck, val_cr["display_name"], val_cr["flow_group"], val_cr["tax_group"], val_cr["annual_max_dollars"], val_cr["is_system"], now),
            )
            existing_rows[ck] = dict(val_cr)
            continue
        if int(prev_r.get("is_system") or 0) == 1:
            continue
        seed = CANONICAL_SEED_CATEGORY_MAP.get(ck)
        if is_untouched_seed_category_rule_row(prev_r) and seed is not None:
            eff_disp = val_cr["display_name"] or seed[0]
            if (eff_disp, val_cr["flow_group"], val_cr["tax_group"], val_cr["annual_max_dollars"]) != (seed[0], seed[1], seed[2], None):
                conn.execute(
                    "UPDATE category_rules SET display_name = ?, flow_group = ?, tax_group = ?, annual_max_dollars = ?, version = version + 1, updated_at = ? WHERE category_key = ?",
                    (eff_disp, val_cr["flow_group"], val_cr["tax_group"], val_cr["annual_max_dollars"], now, ck),
                )
                existing_rows[ck] = {**prev_r, **val_cr, "display_name": eff_disp, "version": 2}
    return set(existing_rows.keys())


def _merge_non_colliding_payee_rules_in_conn(
    conn: sqlite3.Connection,
    raw_payee_rules: Any,
    now: str,
) -> Set[str]:
    """Inserts validated incoming `payee_rules` rows whose normalized `match_pattern` does not yet exist."""
    existing_payee_patterns = {
        normalize_text_key(r["match_pattern"])
        for r in conn.execute("SELECT match_pattern FROM payee_rules").fetchall()
    }
    for pr_i, pr in enumerate(raw_payee_rules or []):
        if not isinstance(pr, dict):
            raise ValueError(f"Row {pr_i + 1} in 'payee_rules' must be a JSON object.")
        val_pr = validate_backup_payee_rule_row(pr, pr_i + 1)
        if val_pr["match_pattern"] in existing_payee_patterns:
            continue
        conn.execute(
            """
            INSERT INTO payee_rules (
                match_pattern, normalized_payee, category, match_mode, source, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, 1, ?)
            """,
            (
                val_pr["match_pattern"],
                val_pr["normalized_payee"],
                val_pr["category"],
                val_pr["match_mode"],
                val_pr["source"],
                now,
            ),
        )
        existing_payee_patterns.add(val_pr["match_pattern"])
    return existing_payee_patterns


def _query_eod_coverage(rconn: sqlite3.Connection) -> Tuple[Set[str], Set[str]]:
    """Returns `(full_history_set, present_any_set)` from `market_prices` (`>= 30` EOD bars vs. any bar)."""
    full_history_set = {
        str(r["ticker"]).strip().upper()
        for r in rconn.execute(
            "SELECT ticker FROM market_prices WHERE COALESCE(source, 'eod') = 'eod' GROUP BY ticker HAVING COUNT(*) >= 30"
        ).fetchall()
    }
    present_any_set = {
        str(r["ticker"]).strip().upper()
        for r in rconn.execute("SELECT DISTINCT ticker FROM market_prices").fetchall()
    }
    return full_history_set, present_any_set


def _upsert_referenced_secondary_portfolios_in_conn(
    conn: sqlite3.Connection,
    normalized_portfolios_pre: Optional[List[Dict[str, Any]]],
    referenced_secondary_pids: Optional[Set[str]],
    now: str,
) -> Tuple[Set[str], Dict[str, str], Set[str]]:
    seed_primary_portfolio(conn)
    p_rows = conn.execute(
        "SELECT id, name, is_primary, sort_order FROM portfolios ORDER BY is_primary DESC, sort_order ASC"
    ).fetchall()
    known_pids = {str(r["id"]) for r in p_rows}
    portfolio_id_remap: Dict[str, str] = {}
    newly_inserted_secondary_pids: Set[str] = set()
    if not normalized_portfolios_pre or not referenced_secondary_pids:
        return known_pids, portfolio_id_remap, newly_inserted_secondary_pids
    existing_pid_by_lower_name = {
        normalize_text_key(r["name"]): str(r["id"])
        for r in p_rows
    }
    max_sort_order = max((int(r["sort_order"] or 0) for r in p_rows), default=0)
    for p in normalized_portfolios_pre:
        p_id = str(p["id"])
        if p_id == PRIMARY_PORTFOLIO_ID or p_id not in referenced_secondary_pids:
            continue
        if p_id in known_pids:
            portfolio_id_remap[p_id] = p_id
            continue
        p_name = normalize_display_text(p["name"])
        colliding_id = existing_pid_by_lower_name.get(normalize_text_key(p_name))
        if colliding_id is not None and colliding_id != PRIMARY_PORTFOLIO_ID:
            portfolio_id_remap[p_id] = colliding_id
            continue
        ins_name = p_name
        if colliding_id == PRIMARY_PORTFOLIO_ID:
            suffix = 2
            while True:
                sfx = f" ({suffix})"
                base = p_name[: max(1, 80 - len(sfx))].rstrip()
                cand_name = f"{base}{sfx}"
                if normalize_text_key(cand_name) not in existing_pid_by_lower_name:
                    ins_name = cand_name
                    break
                suffix += 1
        max_sort_order += 1
        ins_so = max(int(p.get("sort_order", max_sort_order)), max_sort_order)
        ins_strat_src = normalize_portfolio_strategy_source(p.get("strategy_source"), strict=False)
        conn.execute(
            "INSERT INTO portfolios (id, name, strategy_source, is_primary, sort_order, version, created_at, updated_at) "
            "VALUES (?, ?, ?, 0, ?, 1, ?, ?)",
            (
                p_id,
                ins_name,
                ins_strat_src,
                ins_so,
                str(p.get("created_at") or now),
                str(p.get("updated_at") or now),
            ),
        )
        known_pids.add(p_id)
        newly_inserted_secondary_pids.add(p_id)
        existing_pid_by_lower_name[normalize_text_key(ins_name)] = p_id
        portfolio_id_remap[p_id] = p_id
    return known_pids, portfolio_id_remap, newly_inserted_secondary_pids


def _reconcile_portfolio_saved_strategy_sources_in_conn(
    conn: sqlite3.Connection,
    *,
    ss_id_remap: Optional[Dict[str, str]] = None,
    remap_target_pids: Optional[Set[str]] = None,
) -> None:
    """
    Remaps `portfolios.strategy_source = 'saved:<old_id>'` when `saved_strategies` remapped by
    name during merge/replace_accounts, and resets any `'saved:<missing_id>'` not present in
    destination `saved_strategies` to `''`.
    """
    if ss_id_remap:
        for old_ss_id, dest_ss_id in ss_id_remap.items():
            if not old_ss_id or not dest_ss_id or old_ss_id == dest_ss_id:
                continue
            if remap_target_pids is not None:
                if not remap_target_pids:
                    continue
                placeholders = ",".join("?" for _ in remap_target_pids)
                conn.execute(
                    f"UPDATE portfolios SET strategy_source = ? "
                    f"WHERE id IN ({placeholders}) AND TRIM(COALESCE(strategy_source, '')) = ?",
                    [f"saved:{dest_ss_id}", *sorted(remap_target_pids), f"saved:{old_ss_id}"],
                )
            else:
                conn.execute(
                    "UPDATE portfolios SET strategy_source = ? "
                    "WHERE TRIM(COALESCE(strategy_source, '')) = ?",
                    (f"saved:{dest_ss_id}", f"saved:{old_ss_id}"),
                )
    conn.execute(
        """
        UPDATE portfolios
        SET strategy_source = ''
        WHERE EB_LOWER(TRIM(COALESCE(strategy_source, ''))) LIKE 'saved:%'
          AND SUBSTR(TRIM(strategy_source), 7) NOT IN (SELECT id FROM saved_strategies)
        """
    )


def _merge_backup_tables_into_conn(
    conn: sqlite3.Connection,
    tables_in: Dict[str, Any],
    normalized_spot_prices: List[Tuple[str, str, float]],
    prev_rev: int,
    mutation_label: str,
    normalized_portfolios_pre: Optional[List[Dict[str, Any]]] = None,
    referenced_secondary_pids: Optional[Set[str]] = None,
) -> Dict[str, int]:
    """
    Non-destructively merges incoming `portfolios`, `portfolio_sleeves`, `accounts`,
    `transactions`, `transaction_splits`, and `category_rules` into an existing SQLite database,
    matching accounts by `(EB_LOWER(TRIM(name)), account_type)` and skipping duplicate transactions
    by canonical SHA-256 `fingerprint`.
    """
    now = utc_now_iso()
    known_pids, portfolio_id_remap, newly_inserted_secondary_pids = (
        _upsert_referenced_secondary_portfolios_in_conn(
            conn, normalized_portfolios_pre, referenced_secondary_pids, now
        )
    )
    if "portfolio_sleeves" in tables_in and tables_in.get("portfolio_sleeves") is not None:
        all_merge_known_pids = set(known_pids) | {
            str(p["id"]) for p in (normalized_portfolios_pre or [])
        }
        validated_merge_sleeves = validate_backup_portfolio_sleeves_table(
            tables_in.get("portfolio_sleeves"),
            known_pids=all_merge_known_pids,
            fallback_primary_pid=PRIMARY_PORTFOLIO_ID,
            now_iso=now,
            filter_pids=None,
            preserve_explicit_ids=False,
        )
        if newly_inserted_secondary_pids:
            for sl_v in validated_merge_sleeves:
                if sl_v["portfolio_id"] not in newly_inserted_secondary_pids:
                    continue
                conn.execute(
                    "INSERT INTO portfolio_sleeves (portfolio_id, ticker, target_weight_pct, trend_rule, "
                    "defensive_ticker, sort_order, version, updated_at) VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                    (
                        sl_v["portfolio_id"],
                        sl_v["ticker"],
                        sl_v["target_weight_pct"],
                        sl_v["trend_rule"],
                        sl_v["defensive_ticker"],
                        sl_v["sort_order"],
                        sl_v["updated_at"],
                    ),
                )

    existing_accts = conn.execute("SELECT id, name, account_type FROM accounts").fetchall()
    existing_acct_by_sig: Dict[Tuple[str, str], int] = {
        (normalize_text_key(r["name"]), str(r["account_type"]).strip().lower()): int(r["id"])
        for r in existing_accts
    }
    next_acct_id = max((int(r["id"]) for r in existing_accts), default=0) + 1
    acct_id_map: Dict[int, int] = {}
    new_accounts_inserted = 0

    raw_accounts_list = list(tables_in.get("accounts") or [])
    max_explicit_aid = 0
    seen_explicit_aids_pre: Set[int] = set()
    for rec_idx, rec in enumerate(raw_accounts_list):
        if not isinstance(rec, dict):
            raise ValueError(f"Row {rec_idx + 1} in 'accounts' must be a JSON object.")
        p_aid = parse_merge_optional_int(rec.get("id"), f"accounts[{rec_idx + 1}].id")
        if p_aid is not None:
            if p_aid <= 0:
                raise ValueError(f"Account row {rec_idx + 1} 'id' must be a positive integer.")
            if p_aid in seen_explicit_aids_pre:
                raise ValueError(f"Duplicate account id={p_aid} in backup.")
            seen_explicit_aids_pre.add(p_aid)
            if p_aid > max_explicit_aid:
                max_explicit_aid = p_aid
    next_synth_aid = max_explicit_aid + 1

    for rec_idx, rec in enumerate(raw_accounts_list):
        a_name = str(rec.get("name") or "").strip()
        if not a_name:
            raise ValueError(f"Account row {rec_idx + 1} is missing a non-empty 'name'.")
        a_type = str(rec.get("account_type") or "").strip().lower()
        if a_type not in VALID_ACCOUNT_TYPES:
            raise ValueError(f"Invalid account_type '{rec.get('account_type')}' on account row {rec_idx + 1}.")
        parsed_in_aid = parse_merge_optional_int(rec.get("id"), f"accounts[{rec_idx + 1}].id")
        if parsed_in_aid is not None:
            in_aid = parsed_in_aid
        else:
            in_aid = next_synth_aid
            next_synth_aid += 1
        sig = (normalize_text_key(a_name), a_type)
        if sig in existing_acct_by_sig:
            acct_id_map[in_aid] = existing_acct_by_sig[sig]
            continue

        new_aid = next_acct_id
        next_acct_id += 1
        val_a = validate_backup_account_row(
            rec,
            rec_idx + 1,
            known_pids=known_pids,
            portfolio_id_remap=portfolio_id_remap,
            fallback_primary_pid=PRIMARY_PORTFOLIO_ID,
            strict_unknown_pid=False,
        )
        conn.execute(
            """
            INSERT INTO accounts (
                id, name, account_type, owner, is_closed, portfolio_id, institution,
                apy_yield, notes, csv_column_mapping_json,
                last_reconciled_date, last_statement_balance,
                last_download_start, last_download_end, last_download_ledger_bal, last_download_as_of,
                last_download_positions_json,
                is_inherited, inherited_rule, inherited_final_year,
                inherited_death_year, inherited_recalc_spouse, inherited_initial_divisor,
                is_employer_plan, is_deductible_mortgage, simplefin_account_id,
                version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                new_aid, val_a["name"], val_a["account_type"], val_a["owner"], val_a["is_closed"],
                val_a["portfolio_id"], val_a["institution"], val_a["apy_yield"], val_a["notes"],
                val_a["csv_column_mapping_json"], val_a["last_reconciled_date"], val_a["last_statement_balance"],
                val_a["last_download_start"], val_a["last_download_end"], val_a["last_download_ledger_bal"],
                val_a["last_download_as_of"], val_a["last_download_positions_json"],
                val_a["is_inherited"], val_a["inherited_rule"], val_a["inherited_final_year"],
                val_a["inherited_death_year"], val_a["inherited_recalc_spouse"], val_a["inherited_initial_divisor"],
                val_a["is_employer_plan"], val_a["is_deductible_mortgage"], val_a["simplefin_account_id"], now,
            ),
        )
        existing_acct_by_sig[sig] = new_aid
        acct_id_map[in_aid] = new_aid
        new_accounts_inserted += 1

    existing_fp_to_id: Dict[str, int] = {
        str(r["fingerprint"]): int(r["id"])
        for r in conn.execute("SELECT id, fingerprint FROM transactions").fetchall()
        if r["fingerprint"]
    }
    existing_fps: Set[str] = set(existing_fp_to_id.keys())
    max_tx_row = conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM transactions").fetchone()
    next_tx_id = int(max_tx_row["m"] if max_tx_row else 0) + 1

    raw_merge_txs = tables_in.get("transactions") or []
    merge_batch, incoming_split_old_tids = build_backup_canonical_batch(
        raw_merge_txs,
        tables_in.get("transaction_splits"),
        spot_prices=normalized_spot_prices,
        acct_id_map=acct_id_map,
        default_entry_source=ENTRY_SOURCE_DOWNLOADED,
        strict_merge_positive_ids=True,
        reject_explicit_null_numerics=False,
    )

    tx_id_map: Dict[int, int] = {}
    skipped_dup_tid_map: Dict[int, int] = {}
    batch_seen_fps: Set[str] = set()
    kept_txs: List[Dict[str, Any]] = []
    skipped_duplicates = 0

    total_merge_txs = len(merge_batch.rows)
    merge_throttler = ProgressThrottler(every_n=250)
    for draft_idx, draft in enumerate(merge_batch.rows, start=1):
        if total_merge_txs > 0:
            merge_throttler.tick(
                draft_idx,
                total_merge_txs,
                lambda c, t: f"Merging transactions ({c:,} of {t:,} rows)…",
                phase="backup_merge",
            )
        rec = raw_merge_txs[draft.line_number - 1]
        raw_aid = parse_merge_optional_int(rec.get("account_id"), "account_id")
        raw_ta = parse_merge_optional_int(rec.get("transfer_account_id"), "transfer_account_id")
        old_tid = int(draft.source_tx_id or 0)
        mapped_aid = int(draft.account_id or 0)

        explicit_fp = draft.fingerprint
        raw_tx_type_orig = str(rec.get("tx_type") or TX_TYPE_CASH_OUT).strip().lower()

        fp, ext_cand, dup_seq = _disambiguate_backup_tx_fingerprint(
            draft,
            batch_seen_fps,
            account_id_override=mapped_aid,
        )

        matched_existing_fp: Optional[str] = None
        if fp in existing_fps:
            matched_existing_fp = fp
        elif (
            explicit_fp
            and mapped_aid == raw_aid
            and explicit_fp in existing_fps
            and explicit_fp not in batch_seen_fps
        ):
            matched_existing_fp = explicit_fp
        if explicit_fp and mapped_aid == raw_aid:
            batch_seen_fps.add(explicit_fp)

        if matched_existing_fp is not None:
            skipped_duplicates += 1
            if old_tid > 0 and old_tid not in skipped_dup_tid_map and matched_existing_fp in existing_fp_to_id:
                skipped_dup_tid_map[old_tid] = existing_fp_to_id[matched_existing_fp]
            continue

        existing_fps.add(fp)
        new_tid = next_tx_id
        next_tx_id += 1
        if old_tid > 0:
            tx_id_map[old_tid] = new_tid
        stored_ext_id: Optional[str] = (
            ext_cand if (dup_seq > 1 or draft.external_id is not None) else None
        )
        raw_stmt_fp_in = draft.raw_statement_fingerprint
        if raw_stmt_fp_in and mapped_aid != raw_aid and raw_aid is not None:
            eff_raw_amt_chk = draft.raw_statement_amount if draft.raw_statement_amount is not None else draft.amount
            cand_legacy_orig_fps = compute_legacy_raw_statement_fingerprints(
                account_id=raw_aid,
                posted_date=draft.posted_date,
                tx_type=raw_tx_type_orig,
                amount=eff_raw_amt_chk,
                payee=draft.payee,
                external_id=stored_ext_id,
                ticker=draft.ticker,
                shares_delta=draft.shares_delta,
            )
            if raw_stmt_fp_in in cand_legacy_orig_fps:
                raw_stmt_fp_in = compute_raw_statement_fingerprint(
                    account_id=0,
                    posted_date=draft.posted_date,
                    tx_type=raw_tx_type_orig,
                    amount=eff_raw_amt_chk,
                    payee=draft.payee,
                    external_id=stored_ext_id,
                    ticker=draft.ticker,
                    shares_delta=draft.shares_delta,
                )
        kept_txs.append(
            {
                "draft": draft,
                "old_tid": old_tid,
                "id": new_tid,
                "raw_transfer_account_id": raw_ta,
                "external_id": stored_ext_id,
                "raw_statement_fingerprint": raw_stmt_fp_in,
                "fingerprint": fp,
            }
        )

    already_paired_live_tx_ids: Set[int] = {
        int(r["tid"])
        for r in conn.execute(
            """
            SELECT id AS tid FROM transactions WHERE transfer_tx_id IS NOT NULL
            UNION
            SELECT transfer_tx_id AS tid FROM transactions WHERE transfer_tx_id IS NOT NULL
            UNION
            SELECT transfer_tx_id AS tid FROM transaction_splits WHERE transfer_tx_id IS NOT NULL
            """
        ).fetchall()
        if r["tid"] is not None
    }

    def _resolve_merge_counterpart_tid(raw_ref: Optional[int]) -> Optional[int]:
        if raw_ref is None:
            return None
        if raw_ref in tx_id_map:
            return tx_id_map[raw_ref]
        cand_live = skipped_dup_tid_map.get(raw_ref)
        if cand_live is not None and cand_live not in already_paired_live_tx_ids:
            already_paired_live_tx_ids.add(cand_live)
            return cand_live
        return None

    ins_merge_throttler = ProgressThrottler(every_n=250)
    total_kept_txs = len(kept_txs)
    for ins_idx, kt in enumerate(kept_txs, start=1):
        ins_merge_throttler.tick(
            ins_idx,
            total_kept_txs,
            lambda c, t: f"Importing transactions ({c:,} of {t:,} rows)…",
            phase="backup_merge",
        )
        draft = kt["draft"]
        mapped_ta = draft.transfer_account_id
        mapped_ttx = _resolve_merge_counterpart_tid(draft.transfer_tx_id)
        raw_sup = draft.superseded_by_tx_id
        mapped_sup = (
            tx_id_map.get(raw_sup, skipped_dup_tid_map.get(raw_sup))
            if raw_sup is not None
            else None
        )
        is_md_self_xfr = str(kt.get("external_id") or "").startswith("md:selfxfr:")
        if mapped_ttx is None and not is_md_self_xfr:
            mapped_ta = None
        if draft.is_split or is_md_self_xfr:
            ins_tx_type, ins_cat = str(draft.tx_type), draft.category
        else:
            ins_tx_type, ins_cat = normalize_unlinked_transfer_fields(
                str(draft.tx_type), draft.amount, draft.category, mapped_ta
            )
        conn.execute(
            """
            INSERT INTO transactions (
                id, account_id, posted_date, tx_type, payee, amount, category,
                ticker, asset_class, shares_delta, price_per_share, fee, cost_basis_delta,
                transfer_account_id, transfer_tx_id, reconciled, is_split,
                entry_source, reconcile_status, superseded_by_tx_id, reconcile_bridge_window,
                memo, external_id, raw_statement_fingerprint, raw_statement_amount, fingerprint, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                kt["id"],
                int(draft.account_id or 0),
                draft.posted_date,
                ins_tx_type,
                draft.payee,
                draft.amount,
                ins_cat,
                draft.ticker,
                draft.asset_class,
                draft.shares_delta,
                draft.price_per_share,
                draft.fee,
                float(draft.cost_basis_delta if draft.cost_basis_delta is not None else 0.0),
                mapped_ta,
                mapped_ttx,
                1 if draft.reconciled else 0,
                1 if draft.is_split else 0,
                draft.entry_source,
                draft.reconcile_status,
                mapped_sup,
                draft.reconcile_bridge_window,
                draft.memo,
                kt["external_id"],
                kt["raw_statement_fingerprint"],
                draft.raw_statement_amount,
                kt["fingerprint"],
                now,
            ),
        )

    inserted_splits = 0
    for kt in kept_txs:
        draft = kt["draft"]
        if draft.is_split:
            mapped_sp_inputs: List[Dict[str, Any]] = []
            mapped_sp_ttx_ids: List[Optional[int]] = []
            for sp_idx, sp in enumerate(draft.splits):
                raw_sttx = sp.transfer_tx_id
                if raw_sttx is not None and raw_sttx in incoming_split_old_tids:
                    raise ValueError(
                        f"Merged transaction id={kt['old_tid']} split line {sp_idx + 1} cannot link transfer_tx_id={raw_sttx} to an is_split=1 parent."
                    )
                mapped_sttx = _resolve_merge_counterpart_tid(raw_sttx)
                mapped_sta = sp.transfer_account_id
                eff_sp_cat = sp.category
                if raw_sttx is not None and mapped_sttx is None and mapped_sta is not None:
                    mapped_sta = None
                    eff_sp_cat = (
                        eff_sp_cat if eff_sp_cat in PRESERVED_RETIREMENT_UNLINK_CATEGORIES else "transfer"
                    )
                mapped_sp_inputs.append(
                    {
                        "amount": sp.amount,
                        "category": eff_sp_cat,
                        "memo": sp.memo,
                        "transfer_account_id": mapped_sta,
                    }
                )
                mapped_sp_ttx_ids.append(mapped_sttx)

            norm_sp_list = validate_and_normalize_splits(
                conn,
                mapped_sp_inputs,
                parent_account_id=int(draft.account_id or 0),
                parent_amount=draft.amount,
            )
            for norm_sp, mapped_sttx in zip(norm_sp_list, mapped_sp_ttx_ids):
                conn.execute(
                    """
                    INSERT INTO transaction_splits (
                        transaction_id, split_order, amount, category, memo,
                        transfer_account_id, transfer_tx_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        kt["id"],
                        norm_sp["split_order"],
                        norm_sp["amount"],
                        norm_sp["category"],
                        norm_sp["memo"],
                        norm_sp["transfer_account_id"],
                        mapped_sttx,
                    ),
                )
                inserted_splits += 1
    validate_split_counterpart_links(conn)

    ss_id_remap: Dict[str, str] = {}
    if isinstance(tables_in.get("saved_strategies"), list):
        existing_ss_rows = conn.execute("SELECT id, name FROM saved_strategies").fetchall()
        existing_ss_ids = {str(r["id"]) for r in existing_ss_rows}
        existing_ss_id_by_name = {
            normalize_text_key(r["name"]): str(r["id"]) for r in existing_ss_rows
        }
        for ss_i, ss_r in enumerate(tables_in.get("saved_strategies") or []):
            if not isinstance(ss_r, dict):
                raise ValueError(f"Row {ss_i + 1} in 'saved_strategies' must be a JSON object.")
            val_ss = validate_backup_saved_strategy_row(ss_r, ss_i + 1, now)
            ss_name_key = normalize_text_key(val_ss["name"])
            if ss_name_key in existing_ss_id_by_name:
                ss_id_remap[val_ss["id"]] = existing_ss_id_by_name[ss_name_key]
                continue
            if val_ss["id"] in existing_ss_ids:
                continue
            conn.execute(
                "INSERT INTO saved_strategies (id, name, sleeves_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (val_ss["id"], val_ss["name"], val_ss["sleeves_json"], val_ss["created_at"], val_ss["updated_at"]),
            )
            existing_ss_ids.add(val_ss["id"])
            existing_ss_id_by_name[ss_name_key] = val_ss["id"]
    _reconcile_portfolio_saved_strategy_sources_in_conn(
        conn,
        ss_id_remap=ss_id_remap,
        remap_target_pids=newly_inserted_secondary_pids,
    )

    _merge_category_rules_into_conn(conn, tables_in.get("category_rules"), now)
    existing_payee_patterns = _merge_non_colliding_payee_rules_in_conn(
        conn, tables_in.get("payee_rules"), now
    )
    seed_canonical_categories_in_conn(conn, system_only=False)
    ensure_all_observed_categories_in_rules_in_conn(conn, now_iso=now)
    existing_cat_keys = {
        str(r["category_key"]).strip().lower()
        for r in conn.execute("SELECT category_key FROM category_rules").fetchall()
    }

    inserted_capex = 0
    raw_merge_capex = tables_in.get("capex_items") or []
    if raw_merge_capex:
        existing_capex_sigs: Set[Tuple[str, str, str, float, Optional[int]]] = {
            (
                " ".join(str(r["name"] or "").strip().lower().split()),
                str(r["origin_type"] or "planned_future").strip().lower(),
                str(r["target_date"] or "")[:10],
                round(float(r["cost"] or 0.0), 2),
                int(r["linked_transaction_id"]) if r["linked_transaction_id"] is not None else None,
            )
            for r in conn.execute("SELECT name, origin_type, target_date, cost, linked_transaction_id FROM capex_items").fetchall()
        }
        existing_linked_tids: Set[int] = {s[4] for s in existing_capex_sigs if s[4] is not None}
        batch_seen_linked_tids: Set[int] = set()
        conn_acct_eligible: Dict[int, bool] = {
            int(r["id"]): (
                not bool(r["is_closed"]) and not bool(r["is_inherited"])
                and str(r["account_type"] or "").strip().lower() in ELIGIBLE_CAPEX_FUNDING_ACCOUNT_TYPES
            )
            for r in conn.execute(
                "SELECT id, account_type, COALESCE(is_closed, 0) AS is_closed, COALESCE(is_inherited, 0) AS is_inherited FROM accounts"
            ).fetchall()
        }
        dest_today = user_today(get_active_user_timezone(conn=conn))
        for cx_idx, cx in enumerate(raw_merge_capex):
            if not isinstance(cx, dict):
                raise ValueError(f"Row {cx_idx + 1} in 'capex_items' must be a JSON object.")
            raw_ltid = parse_merge_optional_int(cx.get("linked_transaction_id"), f"capex_items[{cx_idx + 1}].linked_transaction_id")
            mapped_ltid = tx_id_map.get(raw_ltid, skipped_dup_tid_map.get(raw_ltid)) if raw_ltid is not None else None
            val_cx = validate_backup_capex_row(
                cx,
                cx_idx + 1,
                conn=conn,
                now_iso=now,
                mapped_ltid=mapped_ltid,
                seen_linked_tids=batch_seen_linked_tids,
                require_cost=False,
                default_start_year=dest_today.year,
                today=dest_today,
            )
            raw_faid = parse_merge_optional_int(cx.get("funding_account_id"), f"capex_items[{cx_idx + 1}].funding_account_id")
            mapped_faid = (
                acct_id_map[raw_faid]
                if (val_cx["funding_source"] != CAPEX_FUNDING_QCD and raw_faid is not None and raw_faid in acct_id_map and conn_acct_eligible.get(acct_id_map[raw_faid], False))
                else None
            )
            cx_sig = (
                " ".join(val_cx["name"].lower().split()),
                val_cx["origin_type"],
                val_cx["target_date"],
                val_cx["cost"],
                mapped_ltid,
            )
            if cx_sig in existing_capex_sigs or (
                mapped_ltid is not None and mapped_ltid in existing_linked_tids
            ):
                continue
            conn.execute(
                """
                INSERT INTO capex_items (
                    name, origin_type, funding_source, owner, funding_account_id, cost, start_year,
                    target_date, created_date, recurrence_years, ongoing_annual_spend_delta,
                    end_year, max_cycles, linked_transaction_id, is_retired, notes, version, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    val_cx["name"],
                    val_cx["origin_type"],
                    val_cx["funding_source"],
                    val_cx["owner"],
                    mapped_faid,
                    val_cx["cost"],
                    val_cx["start_year"],
                    val_cx["target_date"],
                    val_cx["created_date"],
                    val_cx["recurrence_years"],
                    val_cx["ongoing_annual_spend_delta"],
                    val_cx["end_year"],
                    val_cx["max_cycles"],
                    mapped_ltid,
                    val_cx["is_retired"],
                    val_cx["notes"],
                    now,
                ),
            )
            existing_capex_sigs.add(cx_sig)
            if mapped_ltid is not None:
                existing_linked_tids.add(mapped_ltid)
            inserted_capex += 1

    if normalized_spot_prices:
        upsert_archive_spot_prices_in_conn(conn, normalized_spot_prices)

    raw_merge_rc = tables_in.get("report_configs")
    if raw_merge_rc is not None and not isinstance(raw_merge_rc, list):
        raise ValueError("Table 'report_configs' in backup payload must be a list.")
    existing_report_ids = {
        str(r["report_id"])
        for r in conn.execute("SELECT report_id FROM report_configs").fetchall()
    }
    inserted_report_configs = 0
    for rc_i, rc_r in enumerate(raw_merge_rc or []):
        val_rc = validate_backup_report_config_row(rc_r, rc_i + 1, now)
        if val_rc["report_id"] in existing_report_ids:
            continue
        conn.execute(
            """
            INSERT INTO report_configs (
                report_id, is_hidden, default_display_mode, default_chart_type,
                saved_filters_json, sort_order, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                val_rc["report_id"],
                val_rc["is_hidden"],
                val_rc["default_display_mode"],
                val_rc["default_chart_type"],
                val_rc["saved_filters_json"],
                val_rc["sort_order"],
                now,
            ),
        )
        existing_report_ids.add(val_rc["report_id"])
        inserted_report_configs += 1

    if new_accounts_inserted > 0 or existing_acct_by_sig:
        conn.execute("UPDATE user_profile SET onboarding_completed = 1 WHERE id = 1")
    conn.execute(
        "UPDATE system_state SET state_revision = ?, last_mutation_type = ?, last_mutation_at = ? WHERE id = 1",
        (prev_rev + 1, f"{mutation_label}_merge", now),
    )
    return {
        "accounts": new_accounts_inserted,
        "transactions": len(kept_txs),
        "transaction_splits": inserted_splits,
        "capex_items": inserted_capex,
        "skipped_duplicates": skipped_duplicates,
        "category_rules": len(existing_cat_keys),
        "payee_rules": len(existing_payee_patterns),
        "report_configs": inserted_report_configs,
    }


def import_backup_dict(
    state_dict: Dict[str, Any],
    db_path: Optional[Union[str, Path]] = None,
    selected_account_ids: Optional[Any] = None,
    account_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    import_mode: str = "replace",
    preserve_category_rules: bool = False,
) -> Dict[str, int]:
    """
    Atomically hydrates SQLite tables from a `ebenezer_backup_v1` JSON backup,
    Moneydance `.json` archive (`all_items`), or converted Quicken payload, supporting:
      - `import_mode="replace"` (default): full backup restore (preserving profile/portfolios on archive sources)
      - `import_mode="replace_accounts"`: replaces accounts & transactions while keeping profile, portfolios, sleeves & CapEx
        (wiping `category_rules` and `payee_rules` when `preserve_category_rules=False`, or keeping/merging them when `True`)
      - `import_mode="merge"`: non-destructive SHA-256 deduplicated merge into existing accounts & transactions
    """
    if not isinstance(preserve_category_rules, bool):
        raise ValueError("'preserve_category_rules' must be a boolean.")
    clean_mode = str(import_mode or "replace").strip().lower()
    if clean_mode not in ("replace", "replace_accounts", "merge"):
        raise ValueError(
            f"Invalid import_mode '{import_mode}'. Expected 'replace', 'replace_accounts', or 'merge'."
        )

    with progress_scope("backup_import", "Validating backup archive…"):
        return _import_backup_dict_impl(
            state_dict=state_dict,
            db_path=db_path,
            selected_account_ids=selected_account_ids,
            account_overrides=account_overrides,
            clean_mode=clean_mode,
            preserve_category_rules=preserve_category_rules,
        )


def _import_backup_dict_impl(
    state_dict: Dict[str, Any],
    db_path: Optional[Union[str, Path]],
    selected_account_ids: Optional[Any],
    account_overrides: Optional[Dict[str, Dict[str, Any]]],
    clean_mode: str,
    preserve_category_rules: bool,
) -> Dict[str, int]:
    norm_selected_ids: Optional[Set[str]] = (
        {str(x).strip() for x in selected_account_ids if str(x).strip()}
        if selected_account_ids is not None
        else None
    )

    was_moneydance_input = is_moneydance_json_dict(state_dict)
    if was_moneydance_input:
        state_dict = convert_moneydance_to_backup_dict(
            state_dict,
            selected_md_account_ids=norm_selected_ids,
            account_overrides=account_overrides,
        )

    state_dict = migrate_backup_dict(state_dict)
    tables_in = state_dict["tables"]

    is_moneydance_src = was_moneydance_input or state_dict.get("source_format") in (
        "moneydance_json",
        "quicken_csv",
    )

    tables_in = normalize_backup_tables_and_selective_accounts(
        tables_in,
        is_moneydance_src=is_moneydance_src,
        norm_selected_ids=norm_selected_ids,
        account_overrides=account_overrides,
    )

    if isinstance(tables_in.get("accounts"), list) and isinstance(tables_in.get("transactions"), list):
        validate_security_account_types(tables_in["accounts"], tables_in["transactions"])

    is_replace_accts_only = clean_mode == "replace_accounts"
    is_merge_mode = clean_mode == "merge"
    preserve_existing_profile = (
        is_merge_mode
        or is_replace_accts_only
        or not tables_in.get("user_profile")
    )
    preserve_existing_sleeves = (
        is_merge_mode
        or is_replace_accts_only
        or (is_moneydance_src and not tables_in.get("portfolio_sleeves"))
    )
    preserve_existing_portfolios = (
        is_merge_mode
        or is_replace_accts_only
        or preserve_existing_sleeves
        or (is_moneydance_src and not tables_in.get("portfolios"))
    )
    preserve_existing_saved_strategies = (
        is_merge_mode
        or is_replace_accts_only
        or (is_moneydance_src and not tables_in.get("saved_strategies"))
    )
    preserve_existing_capex = (
        is_merge_mode
        or is_replace_accts_only
        or (is_moneydance_src and not tables_in.get("capex_items"))
    )
    if is_replace_accts_only:
        if preserve_category_rules:
            preserve_existing_cat_rules = not tables_in.get("category_rules")
            merge_cat_rules_mode = True
            preserve_existing_payee_rules = True
        else:
            preserve_existing_cat_rules = False
            merge_cat_rules_mode = False
            preserve_existing_payee_rules = False
    else:
        preserve_existing_cat_rules = is_moneydance_src and not tables_in.get("category_rules")
        merge_cat_rules_mode = is_moneydance_src
        preserve_existing_payee_rules = (
            is_merge_mode or (is_moneydance_src and not tables_in.get("payee_rules"))
        )
    preserve_existing_reports = (
        is_merge_mode
        or is_replace_accts_only
        or (
            is_moneydance_src
            and not tables_in.get("report_configs")
        )
    )
    spot_prices = state_dict.get("spot_prices") or []

    now = utc_now_iso()
    normalized_spot_prices, spot_price_tickers = normalize_backup_spot_prices(spot_prices)

    normalized_portfolios_pre: Optional[List[Dict[str, Any]]] = None
    if not preserve_existing_portfolios:
        normalized_portfolios_pre = normalize_backup_portfolios(tables_in.get("portfolios", []), now)
    elif preserve_existing_portfolios and "portfolios" in tables_in:
        normalized_portfolios_pre = normalize_backup_portfolios(tables_in.get("portfolios"), now)

    referenced_secondary_pids: Set[str] = set()
    if preserve_existing_portfolios:
        raw_accts_for_pids = tables_in.get("accounts", [])
        if not isinstance(raw_accts_for_pids, list):
            raise ValueError("Table 'accounts' in backup payload must be a list.")
        for acct_rec in raw_accts_for_pids:
            if not isinstance(acct_rec, dict):
                continue
            acct_t = str(acct_rec.get("account_type") or "").strip().lower()
            if acct_t in INVESTMENT_ACCOUNT_TYPES:
                pid_s = str(acct_rec.get("portfolio_id") or "").strip()
                if pid_s and pid_s != PRIMARY_PORTFOLIO_ID:
                    referenced_secondary_pids.add(pid_s)
        if "portfolio_sleeves" in tables_in:
            raw_sl_chk = tables_in.get("portfolio_sleeves")
            if not isinstance(raw_sl_chk, list):
                raise ValueError("Table 'portfolio_sleeves' in backup payload must be a list.")
            for sl_idx, sl_rec in enumerate(raw_sl_chk):
                if not isinstance(sl_rec, dict):
                    raise ValueError(f"Row {sl_idx + 1} in 'portfolio_sleeves' must be a JSON object.")

    if "user_profile" in tables_in and tables_in.get("user_profile") is not None:
        raw_prof_pre = tables_in.get("user_profile")
        if not isinstance(raw_prof_pre, list):
            raise ValueError("Table 'user_profile' in backup payload must be a list.")
        for prof_idx_pre, prof_rec_pre in enumerate(raw_prof_pre):
            if not isinstance(prof_rec_pre, dict):
                raise ValueError(
                    f"Row {prof_idx_pre + 1} in 'user_profile' must be a JSON object."
                )
            if DecumulationKeys.RETIREMENT_PLANNING_MODE in prof_rec_pre:
                normalize_retirement_planning_mode(
                    prof_rec_pre.get(DecumulationKeys.RETIREMENT_PLANNING_MODE), strict=True
                )

    parsed_tracked_tickers: Optional[List[str]] = None
    sweep_check_syms: Set[str] = set()
    if not preserve_existing_profile:
        raw_prof_list = tables_in.get("user_profile", [])
        if not isinstance(raw_prof_list, list):
            raise ValueError("Table 'user_profile' in backup payload must be a list.")
        for prof_idx, prof_rec in enumerate(raw_prof_list):
            if not isinstance(prof_rec, dict):
                raise ValueError(f"Row {prof_idx + 1} in 'user_profile' must be a JSON object.")
            normalize_backup_market_poll_interval(prof_rec)
            if "intraday_poll_interval" in prof_rec and prof_rec["intraday_poll_interval"] is not None:
                normalize_intraday_poll_interval(prof_rec["intraday_poll_interval"], strict=True)
            if "user_timezone" in prof_rec:
                if prof_rec["user_timezone"] is None:
                    raise ValueError("user_timezone in user_profile cannot be null.")
                validate_user_timezone(prof_rec["user_timezone"])
            if "tracked_market_tickers" in prof_rec:
                raw_tt = prof_rec["tracked_market_tickers"]
                if raw_tt is None or not str(raw_tt).strip():
                    parsed_tracked_tickers = parse_tracked_market_tickers(
                        DEFAULT_TRACKED_MARKET_TICKERS, strict=True
                    )
                else:
                    parsed_tracked_tickers = parse_tracked_market_tickers(raw_tt, strict=True)
            if "defensive_sweep_ticker" in prof_rec:
                norm_dst = normalize_defensive_sweep_ticker(
                    prof_rec["defensive_sweep_ticker"], strict=True
                )
                if norm_dst != "CASH":
                    sweep_check_syms.add(norm_dst)
            for g_col, _, g_min, g_max in GUARDRAIL_PROFILE_SPECS:
                if g_col in prof_rec:
                    validate_guardrail_float(g_col, prof_rec[g_col], g_min, g_max)
            if DecumulationKeys.INFLATION_RATE in prof_rec:
                validate_guardrail_float(
                    DecumulationKeys.INFLATION_RATE,
                    prof_rec[DecumulationKeys.INFLATION_RATE],
                    CALC_MIN_INFLATION_RATE,
                    CALC_MAX_INFLATION_RATE,
                )
            if "gdrive_sync_path" in prof_rec:
                validate_gdrive_sync_path(prof_rec["gdrive_sync_path"])

    incoming_sleeve_tickers: Set[str] = set()
    if not preserve_existing_sleeves:
        raw_sleeve_list = tables_in.get("portfolio_sleeves", [])
        if not isinstance(raw_sleeve_list, list):
            raise ValueError("Table 'portfolio_sleeves' in backup payload must be a list.")
        for sl_idx, sl_rec in enumerate(raw_sleeve_list):
            if not isinstance(sl_rec, dict):
                raise ValueError(f"Row {sl_idx + 1} in 'portfolio_sleeves' must be a JSON object.")
            for sym_field in ("ticker", "defensive_ticker"):
                sl_sym = str(sl_rec.get(sym_field) or "").strip().upper()
                if sl_sym and sl_sym != "CASH":
                    incoming_sleeve_tickers.add(sl_sym)

    if not preserve_existing_saved_strategies:
        raw_ss_list = tables_in.get("saved_strategies", [])
        if not isinstance(raw_ss_list, list):
            raise ValueError("Table 'saved_strategies' in backup payload must be a list.")
        for ss_idx, ss_rec in enumerate(raw_ss_list):
            if not isinstance(ss_rec, dict):
                raise ValueError(f"Row {ss_idx + 1} in 'saved_strategies' must be a JSON object.")
            raw_sj = ss_rec.get("sleeves_json")
            parsed_sj = None
            if isinstance(raw_sj, list):
                raw_sj_chk = json.dumps(raw_sj, allow_nan=False)
                parsed_sj = parse_strict_json_str(raw_sj_chk)
            elif isinstance(raw_sj, str) and raw_sj.strip():
                try:
                    parsed_sj = parse_strict_json_str(raw_sj)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(
                        f"saved_strategies row {ss_idx + 1} has invalid sleeves_json: {exc}"
                    ) from exc
            if isinstance(parsed_sj, list):
                for sl_item in parsed_sj:
                    if isinstance(sl_item, dict):
                        for sym_field in ("ticker", "defensive_ticker"):
                            sl_sym = str(sl_item.get(sym_field) or "").strip().upper()
                            if sl_sym and sl_sym != "CASH":
                                incoming_sleeve_tickers.add(sl_sym)

    raw_tx_list = tables_in.get("transactions", [])
    if not isinstance(raw_tx_list, list):
        raise ValueError("Table 'transactions' in backup payload must be a list.")
    net_shares_by_acct_sym: Dict[Tuple[Any, str], float] = {}
    priced_tx_tickers: Set[str] = set()
    for tx_rec in raw_tx_list:
        if not isinstance(tx_rec, dict):
            continue
        if (
            str(tx_rec.get("reconcile_status") or RECONCILE_STATUS_ACTIVE).strip().lower()
            == RECONCILE_STATUS_SUPERSEDED
        ):
            continue
        tx_sym = str(tx_rec.get("ticker") or "").strip().upper()
        if not tx_sym or tx_sym == "CASH":
            continue
        try:
            sh_delta = float(tx_rec.get("shares_delta") or 0.0)
        except (TypeError, ValueError, OverflowError):
            continue
        try:
            px_val = float(tx_rec.get("price_per_share") or 0.0)
            cb_val = float(tx_rec.get("cost_basis_delta") or 0.0)
            amt_val = float(tx_rec.get("amount") or 0.0)
            if (
                str(tx_rec.get("tx_type") or "").strip().lower() != "stock_split"
                and (px_val > 0.0 or cb_val > 0.0 or abs(amt_val) > 0.0)
            ):
                priced_tx_tickers.add(tx_sym)
        except (TypeError, ValueError, OverflowError):
            pass
        acct_key = tx_rec.get("account_id")
        net_shares_by_acct_sym[(acct_key, tx_sym)] = (
            net_shares_by_acct_sym.get((acct_key, tx_sym), 0.0) + sh_delta
        )
    open_holding_tickers: Set[str] = {
        sym
        for (_, sym), net_sh in net_shares_by_acct_sym.items()
        if abs(net_sh) > 0.000001
    }

    init_database(db_path=db_path)

    if (is_replace_accts_only or is_merge_mode) and referenced_secondary_pids and normalized_portfolios_pre:
        with get_db_connection(db_path=db_path, write=False) as rconn_p:
            existing_p_rows = rconn_p.execute("SELECT id, name FROM portfolios").fetchall()
        existing_pids = {str(r["id"]) for r in existing_p_rows}
        existing_pid_by_lower_name = {
            " ".join(str(r["name"] or "").strip().split()).lower(): str(r["id"])
            for r in existing_p_rows
        }
        pre_newly_inserted_pids: Set[str] = set()
        for p in normalized_portfolios_pre:
            p_id = str(p["id"])
            if p_id == PRIMARY_PORTFOLIO_ID or p_id not in referenced_secondary_pids:
                continue
            if p_id in existing_pids:
                continue
            colliding_id = existing_pid_by_lower_name.get(str(p["name"]).strip().lower())
            if colliding_id is not None and colliding_id != PRIMARY_PORTFOLIO_ID:
                continue
            pre_newly_inserted_pids.add(p_id)
        if pre_newly_inserted_pids and "portfolio_sleeves" in tables_in:
            for sl_rec in (tables_in.get("portfolio_sleeves") or []):
                if not isinstance(sl_rec, dict):
                    continue
                sl_pid = str(sl_rec.get("portfolio_id") or "").strip()
                if sl_pid in pre_newly_inserted_pids:
                    for sym_field in ("ticker", "defensive_ticker"):
                        sl_sym = str(sl_rec.get(sym_field) or "").strip().upper()
                        if sl_sym and sl_sym != "CASH":
                            incoming_sleeve_tickers.add(sl_sym)

    offline_mode = is_offline_market_mode()
    offline_bundle = get_offline_eod_bundle() if offline_mode else None
    offline_imp_map = offline_bundle.get("tickers", {}) if offline_bundle is not None else {}

    tracked_check_syms = [
        sym for sym in (parsed_tracked_tickers or []) if sym not in spot_price_tickers
    ]
    sleeve_check_syms = sorted(incoming_sleeve_tickers)
    holding_check_syms = sorted(
        sym for sym in open_holding_tickers if not is_synthetic_or_non_yahoo_symbol(sym)
    )
    offline_spot_syms = {sym for sym in spot_price_tickers if sym in offline_imp_map}
    strategy_seed_syms = sorted(
        sym
        for sym in (
            set(tracked_check_syms)
            | incoming_sleeve_tickers
            | sweep_check_syms
            | offline_spot_syms
        )
        if not is_synthetic_or_non_yahoo_symbol(sym)
    )

    if holding_check_syms:
        try_seed_register_tickers(holding_check_syms, db_path=db_path)

    can_validate_public_eod = bool(
        offline_bundle is not None
        or (not offline_mode and yahoo_live_requests_allowed())
    )

    if tracked_check_syms or sleeve_check_syms or holding_check_syms or sweep_check_syms or strategy_seed_syms:
        with get_db_connection(db_path=db_path, write=False) as rconn:
            eod_cov_imp = query_eod_coverage_by_ticker(rconn, strategy_seed_syms)
            bf_stat_imp, min_tx_imp, req_end_imp = query_backfill_and_min_tx_by_ticker(
                rconn, strategy_seed_syms
            )
            full_history_set, present_any_set = _query_eod_coverage(rconn)
        need_seed_syms = [
            sym
            for sym in strategy_seed_syms
            if not ticker_has_complete_eod_history(
                sym,
                eod_stats=eod_cov_imp,
                bundled_tickers=offline_imp_map,
                status_by_sym=bf_stat_imp,
                min_tx_by_sym=min_tx_imp,
                required_end_by_sym=req_end_imp,
            )
        ]
        seed_res: Dict[str, Any] = {}
        if need_seed_syms and can_validate_public_eod:
            seed_res = ensure_market_data_seeded(
                db_path=db_path,
                extra_tickers=need_seed_syms,
                strict_extra_tickers=False,
            )
            with get_db_connection(db_path=db_path, write=False) as rconn:
                full_history_set, present_any_set = _query_eod_coverage(rconn)
        if can_validate_public_eod and (
            offline_bundle is not None
            or (
                yahoo_live_requests_allowed()
                and not seed_res.get("network_unreachable")
                and not seed_res.get("rate_limited")
            )
        ):
            missing_tracked = [sym for sym in tracked_check_syms if sym not in present_any_set]
            if missing_tracked:
                raise ValueError(f"Unknown or unavailable market ticker '{missing_tracked[0]}'.")
            missing_sleeves = [sym for sym in sleeve_check_syms if sym not in full_history_set]
            if missing_sleeves:
                raise ValueError(f"Unknown or unavailable sleeve ticker '{missing_sleeves[0]}'.")
            missing_sweep = [sym for sym in sorted(sweep_check_syms) if sym not in full_history_set]
            if missing_sweep:
                raise ValueError(
                    f"Defensive sweep ticker '{missing_sweep[0]}' requires at least 30 empirical EOD bars."
                )
        unpriced_holdings = [
            sym
            for sym in sorted(open_holding_tickers)
            if sym not in spot_price_tickers
            and sym not in present_any_set
            and sym not in priced_tx_tickers
        ]
        if unpriced_holdings:
            raise ValueError(
                f"Open holding ticker '{unpriced_holdings[0]}' has no transaction price, cost basis, or market quote."
            )

    row_counts: Dict[str, int] = {}

    try:
        with get_db_connection(db_path=db_path, write=True) as conn:
            prev_sys = conn.execute(
                "SELECT state_revision, COALESCE(created_via_mcp, 0) AS created_via_mcp FROM system_state WHERE id = 1"
            ).fetchone()
            prev_rev = int(prev_sys["state_revision"]) if prev_sys else 0
            prev_created_via_mcp = int(prev_sys["created_via_mcp"] or 0) if prev_sys else 0
            mutation_label = "moneydance_import" if is_moneydance_src else "backup_import"

            if is_merge_mode:
                return _merge_backup_tables_into_conn(
                    conn=conn,
                    tables_in=tables_in,
                    normalized_spot_prices=normalized_spot_prices,
                    prev_rev=prev_rev,
                    mutation_label=mutation_label,
                    normalized_portfolios_pre=normalized_portfolios_pre,
                    referenced_secondary_pids=referenced_secondary_pids,
                )

            # Break self-referential transfer_tx_id foreign/logical links before deleting rows
            conn.execute("UPDATE transaction_splits SET transfer_tx_id = NULL")
            conn.execute("UPDATE transactions SET transfer_tx_id = NULL")
            if preserve_existing_capex:
                detach_linked_capex_items_in_conn(conn, clear_funding_account=True)
            for tbl in reversed(BACKUP_EXPORT_TABLES):
                if tbl == "user_profile" and preserve_existing_profile:
                    continue
                if tbl == "portfolios" and preserve_existing_portfolios:
                    continue
                if tbl == "portfolio_sleeves" and preserve_existing_sleeves:
                    continue
                if tbl == "saved_strategies" and preserve_existing_saved_strategies:
                    continue
                if tbl == "capex_items" and preserve_existing_capex:
                    continue
                if tbl == "category_rules" and (preserve_existing_cat_rules or merge_cat_rules_mode):
                    continue
                if tbl == "payee_rules" and preserve_existing_payee_rules:
                    continue
                if tbl == "report_configs" and preserve_existing_reports:
                    continue
                conn.execute(f"DELETE FROM {tbl}")

            now = utc_now_iso()
            seen_tx_fingerprints: Set[str] = set()
            replace_tx_batch: Optional[CanonicalStatementBatch] = None
            known_portfolio_ids: Set[str] = set()
            portfolio_id_remap: Dict[str, str] = {}
            newly_inserted_secondary_pids: Set[str] = set()
            fallback_primary_pid: str = PRIMARY_PORTFOLIO_ID
            for tbl in BACKUP_EXPORT_TABLES:
                if tbl == "user_profile" and preserve_existing_profile:
                    prof_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM user_profile").fetchone()["c"])
                    row_counts[tbl] = prof_cnt
                    continue
                if tbl == "portfolios" and preserve_existing_portfolios:
                    (
                        known_portfolio_ids,
                        portfolio_id_remap,
                        newly_inserted_secondary_pids,
                    ) = _upsert_referenced_secondary_portfolios_in_conn(
                        conn,
                        normalized_portfolios_pre,
                        referenced_secondary_pids,
                        now,
                    )
                    fallback_primary_pid = PRIMARY_PORTFOLIO_ID
                    row_counts[tbl] = int(conn.execute("SELECT COUNT(*) AS c FROM portfolios").fetchone()["c"])
                    continue
                if tbl == "portfolio_sleeves" and preserve_existing_sleeves:
                    if not newly_inserted_secondary_pids:
                        slv_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM portfolio_sleeves").fetchone()["c"])
                        row_counts[tbl] = slv_cnt
                        continue
                if tbl == "saved_strategies" and preserve_existing_saved_strategies:
                    ss_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM saved_strategies").fetchone()["c"])
                    row_counts[tbl] = ss_cnt
                    continue
                if tbl == "capex_items" and preserve_existing_capex:
                    cx_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM capex_items").fetchone()["c"])
                    row_counts[tbl] = cx_cnt
                    continue
                if tbl == "category_rules" and preserve_existing_cat_rules:
                    cr_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM category_rules").fetchone()["c"])
                    row_counts[tbl] = cr_cnt
                    continue
                if tbl == "payee_rules" and preserve_existing_payee_rules:
                    if is_replace_accts_only and isinstance(tables_in.get("payee_rules"), list):
                        _merge_non_colliding_payee_rules_in_conn(
                            conn, tables_in.get("payee_rules"), now
                        )
                    pr_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM payee_rules").fetchone()["c"])
                    row_counts[tbl] = pr_cnt
                    continue
                if tbl == "report_configs" and preserve_existing_reports:
                    if is_replace_accts_only and "report_configs" in tables_in and tables_in.get("report_configs") is not None:
                        raw_ra_rc = tables_in.get("report_configs")
                        if not isinstance(raw_ra_rc, list):
                            raise ValueError("Table 'report_configs' in backup payload must be a list.")
                        seen_ra_rc_ids: Set[str] = set()
                        for rc_i, rc_in in enumerate(raw_ra_rc):
                            val_rc_in = validate_backup_report_config_row(rc_in, rc_i + 1, now)
                            if val_rc_in["report_id"] in seen_ra_rc_ids:
                                raise ValueError(
                                    f"Duplicate report_configs report_id '{val_rc_in['report_id']}' on row {rc_i + 1}."
                                )
                            seen_ra_rc_ids.add(val_rc_in["report_id"])
                            conn.execute(
                                """
                                INSERT INTO report_configs (
                                    report_id, is_hidden, default_display_mode, default_chart_type,
                                    saved_filters_json, sort_order, version, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                ON CONFLICT(report_id) DO UPDATE SET
                                    is_hidden = excluded.is_hidden,
                                    default_display_mode = excluded.default_display_mode,
                                    default_chart_type = excluded.default_chart_type,
                                    saved_filters_json = excluded.saved_filters_json,
                                    sort_order = excluded.sort_order,
                                    version = report_configs.version + 1,
                                    updated_at = excluded.updated_at
                                """,
                                (
                                    val_rc_in["report_id"],
                                    val_rc_in["is_hidden"],
                                    val_rc_in["default_display_mode"],
                                    val_rc_in["default_chart_type"],
                                    val_rc_in["saved_filters_json"],
                                    val_rc_in["sort_order"],
                                    val_rc_in["version"],
                                    val_rc_in["updated_at"],
                                ),
                            )
                    row_counts[tbl] = int(
                        conn.execute("SELECT COUNT(*) AS c FROM report_configs").fetchone()["c"]
                    )
                    continue

                records = tables_in.get(tbl, [])
                if not isinstance(records, list):
                    raise ValueError(f"Table '{tbl}' in backup payload must be a list.")
                if tbl == "portfolios":
                    records = normalized_portfolios_pre if normalized_portfolios_pre is not None else normalize_backup_portfolios(records, now)
                    known_portfolio_ids = {str(p["id"]) for p in records}
                    fallback_primary_pid = PRIMARY_PORTFOLIO_ID
                if tbl == "portfolio_sleeves":
                    all_rep_known_pids = set(known_portfolio_ids)
                    if preserve_existing_sleeves:
                        all_rep_known_pids |= {
                            str(p["id"]) for p in (normalized_portfolios_pre or [])
                        }
                    validated_rep_sleeves = validate_backup_portfolio_sleeves_table(
                        records,
                        known_pids=all_rep_known_pids,
                        fallback_primary_pid=fallback_primary_pid,
                        now_iso=now,
                        filter_pids=None,
                        preserve_explicit_ids=(not preserve_existing_sleeves),
                    )
                    if preserve_existing_sleeves:
                        records = [
                            sl_r
                            for sl_r in validated_rep_sleeves
                            if sl_r["portfolio_id"] in newly_inserted_secondary_pids
                        ]
                    else:
                        records = validated_rep_sleeves
                if tbl == "category_rules":
                    if merge_cat_rules_mode:
                        _merge_category_rules_into_conn(conn, records, now)
                        row_counts[tbl] = int(
                            conn.execute("SELECT COUNT(*) AS c FROM category_rules").fetchone()["c"]
                        )
                        continue
                    deduped_cat_rows: Dict[str, Tuple[str, str, str, str, Optional[float], int, int, str]] = {}
                    seen_exact_raw_keys: Set[str] = set()
                    for rec_idx, rec in enumerate(records):
                        if not isinstance(rec, dict):
                            raise ValueError(f"Row {rec_idx + 1} in 'category_rules' must be a JSON object.")
                        val_cr_rep = validate_backup_category_rule_row(rec, rec_idx + 1)
                        raw_norm_k = normalize_category_key(str(rec.get("category_key") or ""))
                        if raw_norm_k in seen_exact_raw_keys:
                            raise ValueError(
                                f"Duplicate category_rules category_key '{raw_norm_k}' on row {rec_idx + 1}."
                            )
                        seen_exact_raw_keys.add(raw_norm_k)
                        ck_rep = val_cr_rep["category_key"]
                        cr_ver = 1
                        if rec.get("version") is not None:
                            parsed_cr_ver = parse_merge_optional_int(
                                rec.get("version"), f"category_rules[{rec_idx + 1}].version"
                            )
                            if parsed_cr_ver is None or parsed_cr_ver < 1:
                                raise ValueError(f"category_rules[{rec_idx + 1}].version must be >= 1.")
                            cr_ver = parsed_cr_ver
                        cr_upd = str(rec.get("updated_at") or now)
                        prev_cr = deduped_cat_rows.get(ck_rep)
                        if prev_cr is None:
                            deduped_cat_rows[ck_rep] = (
                                ck_rep, val_cr_rep["display_name"], val_cr_rep["flow_group"],
                                val_cr_rep["tax_group"], val_cr_rep["annual_max_dollars"],
                                val_cr_rep["is_system"], cr_ver, cr_upd,
                            )
                        else:
                            eff_cap = val_cr_rep["annual_max_dollars"] if prev_cr[4] is None else prev_cr[4]
                            deduped_cat_rows[ck_rep] = (
                                ck_rep, prev_cr[1] or val_cr_rep["display_name"], prev_cr[2],
                                prev_cr[3], eff_cap, prev_cr[5], max(prev_cr[6], cr_ver), cr_upd,
                            )
                    if deduped_cat_rows:
                        conn.executemany(
                            "INSERT INTO category_rules (category_key, display_name, flow_group, tax_group, annual_max_dollars, is_system, version, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            list(deduped_cat_rows.values()),
                        )
                    row_counts[tbl] = len(deduped_cat_rows)
                    continue
                if tbl == "transactions":
                    replace_tx_batch, _ = build_backup_canonical_batch(
                        records,
                        tables_in.get("transaction_splits"),
                        spot_prices=normalized_spot_prices,
                        acct_id_map=None,
                        default_entry_source="user_entered",
                        strict_merge_positive_ids=False,
                        reject_explicit_null_numerics=True,
                    )
                if tbl == "transaction_splits":
                    assert replace_tx_batch is not None
                    split_rows_with_id: List[
                        Tuple[int, int, int, float, str, str, Optional[int], Optional[int]]
                    ] = []
                    split_rows_no_id: List[
                        Tuple[int, int, float, str, str, Optional[int], Optional[int]]
                    ] = []
                    for draft in replace_tx_batch.rows:
                        if not draft.is_split:
                            continue
                        tid = int(draft.source_tx_id or 0)
                        norm_sp_list = validate_and_normalize_splits(
                            conn,
                            [
                                {
                                    "amount": sp.amount,
                                    "category": sp.category,
                                    "memo": sp.memo,
                                    "transfer_account_id": sp.transfer_account_id,
                                }
                                for sp in draft.splits
                            ],
                            parent_account_id=int(draft.account_id or 0),
                            parent_amount=draft.amount,
                        )
                        for sp_draft, norm_sp in zip(draft.splits, norm_sp_list):
                            if sp_draft.split_id is not None:
                                split_rows_with_id.append(
                                    (
                                        sp_draft.split_id,
                                        tid,
                                        norm_sp["split_order"],
                                        norm_sp["amount"],
                                        norm_sp["category"],
                                        norm_sp["memo"],
                                        norm_sp["transfer_account_id"],
                                        sp_draft.transfer_tx_id,
                                    )
                                )
                            else:
                                split_rows_no_id.append(
                                    (
                                        tid,
                                        norm_sp["split_order"],
                                        norm_sp["amount"],
                                        norm_sp["category"],
                                        norm_sp["memo"],
                                        norm_sp["transfer_account_id"],
                                        sp_draft.transfer_tx_id,
                                    )
                                )

                    if split_rows_with_id:
                        conn.executemany(
                            """
                            INSERT INTO transaction_splits (
                                id, transaction_id, split_order, amount, category, memo,
                                transfer_account_id, transfer_tx_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            split_rows_with_id,
                        )
                    if split_rows_no_id:
                        conn.executemany(
                            """
                            INSERT INTO transaction_splits (
                                transaction_id, split_order, amount, category, memo,
                                transfer_account_id, transfer_tx_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            split_rows_no_id,
                        )
                    validate_split_counterpart_links(conn)
                    row_counts[tbl] = len(split_rows_with_id) + len(split_rows_no_id)
                    continue
                valid_cols = {
                    r["name"] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()
                }
                batches_by_cols: Dict[Tuple[str, ...], List[List[Any]]] = {}
                seen_replace_linked_tids: Set[int] = set()
                seen_replace_ss_names: Set[str] = set()
                seen_replace_payee_patterns: Set[str] = set()
                seen_replace_report_ids: Set[str] = set()
                inserted = 0
                total_tbl_records = len(records)
                tx_imp_throttler = ProgressThrottler(every_n=250) if tbl == "transactions" else None
                for rec_idx, rec in enumerate(records):
                    if tx_imp_throttler is not None and total_tbl_records > 0:
                        tx_imp_throttler.tick(
                            rec_idx + 1,
                            total_tbl_records,
                            lambda c, t: f"Importing transactions ({c:,} of {t:,} rows)…",
                            phase="backup_import",
                        )
                    if not isinstance(rec, dict):
                        raise ValueError(f"Row {rec_idx + 1} in '{tbl}' must be a JSON object.")
                    filtered = {k: v for k, v in rec.items() if k in valid_cols}
                    if not filtered and tbl not in (
                        "user_profile",
                        "report_configs",
                    ):
                        continue
                    if "updated_at" in valid_cols and not filtered.get("updated_at"):
                        filtered["updated_at"] = now

                    if tbl == "system_state":
                        filtered["app_version"] = APP_VERSION
                        filtered["created_via_mcp"] = prev_created_via_mcp
                        if "migrated_at" not in filtered or filtered["migrated_at"] is None:
                            filtered["migrated_at"] = ""
                    elif tbl == "user_profile":
                        filtered = validate_backup_user_profile_row(rec, filtered)
                    elif tbl == "accounts":
                        if filtered.get("id") is not None:
                            filtered["id"] = parse_merge_optional_int(
                                filtered["id"], f"accounts[{rec_idx + 1}].id"
                            )
                        if "version" in filtered:
                            if filtered.get("version") is None:
                                filtered.pop("version", None)
                            else:
                                ver_int = parse_merge_optional_int(
                                    filtered["version"], f"accounts[{rec_idx + 1}].version"
                                )
                                if ver_int is None or ver_int < 1:
                                    raise ValueError(f"accounts[{rec_idx + 1}].version must be >= 1.")
                                filtered["version"] = ver_int
                        val_acct_rep = validate_backup_account_row(
                            filtered,
                            rec_idx + 1,
                            known_pids=known_portfolio_ids,
                            portfolio_id_remap=portfolio_id_remap if preserve_existing_portfolios else {},
                            fallback_primary_pid=fallback_primary_pid,
                            strict_unknown_pid=True,
                        )
                        for ak, av in val_acct_rep.items():
                            if ak in filtered or ak in (
                                "account_type", "portfolio_id", "is_employer_plan", "is_deductible_mortgage",
                                "last_download_positions_json",
                                "is_inherited", "inherited_rule", "inherited_final_year", "inherited_death_year",
                                "inherited_recalc_spouse", "inherited_initial_divisor",
                            ):
                                filtered[ak] = av
                    elif tbl == "capex_items":
                        if filtered.get("id") is not None:
                            filtered["id"] = parse_merge_optional_int(
                                filtered["id"], f"capex_items[{rec_idx + 1}].id"
                            )
                        if "version" in filtered:
                            if filtered.get("version") is None:
                                filtered.pop("version", None)
                            else:
                                cx_ver = parse_merge_optional_int(
                                    filtered["version"], f"capex_items[{rec_idx + 1}].version"
                                )
                                if cx_ver is not None and cx_ver < 1:
                                    raise ValueError(f"capex_items[{rec_idx + 1}].version must be >= 1.")
                                filtered["version"] = cx_ver
                        ltid_chk = (
                            parse_merge_optional_int(
                                filtered["linked_transaction_id"],
                                f"capex_items[{rec_idx + 1}].linked_transaction_id",
                            )
                            if filtered.get("linked_transaction_id") is not None
                            else None
                        )
                        rep_today = user_today(get_active_user_timezone(conn=conn))
                        val_cx_rep = validate_backup_capex_row(
                            rec,
                            rec_idx + 1,
                            conn=conn,
                            now_iso=now,
                            mapped_ltid=ltid_chk,
                            seen_linked_tids=seen_replace_linked_tids,
                            require_cost=True,
                            default_start_year=rep_today.year,
                            today=rep_today,
                        )
                        filtered.update(val_cx_rep)
                        if val_cx_rep["funding_source"] == CAPEX_FUNDING_QCD:
                            filtered["funding_account_id"] = None
                        elif "funding_account_id" in filtered and filtered["funding_account_id"] is not None:
                            filtered["funding_account_id"] = validate_capex_funding_account_in_conn(
                                conn, filtered["funding_account_id"], val_cx_rep["funding_source"]
                            )
                    elif tbl == "portfolio_sleeves":
                        pass
                    elif tbl == "saved_strategies":
                        val_ss_rep = validate_backup_saved_strategy_row(filtered, rec_idx + 1, now)
                        ss_rep_key = normalize_text_key(val_ss_rep["name"])
                        if ss_rep_key in seen_replace_ss_names:
                            raise ValueError(
                                f"Duplicate saved_strategies name '{val_ss_rep['name']}' on row {rec_idx + 1}."
                            )
                        seen_replace_ss_names.add(ss_rep_key)
                        filtered.update(val_ss_rep)
                    elif tbl == "payee_rules":
                        filtered.pop("id", None)
                        val_pr_rep = validate_backup_payee_rule_row(filtered, rec_idx + 1)
                        if val_pr_rep["match_pattern"] in seen_replace_payee_patterns:
                            raise ValueError(
                                f"Duplicate payee_rules match_pattern '{val_pr_rep['match_pattern']}' on row {rec_idx + 1}."
                            )
                        seen_replace_payee_patterns.add(val_pr_rep["match_pattern"])
                        filtered.update(val_pr_rep)
                    elif tbl == "report_configs":
                        val_rc_rep = validate_backup_report_config_row(rec, rec_idx + 1, now)
                        if val_rc_rep["report_id"] in seen_replace_report_ids:
                            raise ValueError(
                                f"Duplicate report_configs report_id '{val_rc_rep['report_id']}' on row {rec_idx + 1}."
                            )
                        seen_replace_report_ids.add(val_rc_rep["report_id"])
                        filtered = dict(val_rc_rep)
                    elif tbl == "transactions":
                        assert replace_tx_batch is not None
                        draft = replace_tx_batch.rows[rec_idx]
                        if rec.get("id") is not None or draft.is_split:
                            filtered["id"] = int(draft.source_tx_id or 0)
                        if "version" in filtered:
                            if filtered.get("version") is None:
                                filtered.pop("version", None)
                            else:
                                tx_ver = parse_merge_optional_int(
                                    filtered["version"], f"transactions[{rec_idx + 1}].version"
                                )
                                if tx_ver is None or tx_ver < 1:
                                    raise ValueError(f"transactions[{rec_idx + 1}].version must be >= 1.")
                                filtered["version"] = tx_ver
                        filtered["account_id"] = int(draft.account_id or 0)
                        filtered["posted_date"] = draft.posted_date
                        filtered["tx_type"] = str(draft.tx_type)
                        filtered["payee"] = draft.payee
                        filtered["amount"] = draft.amount
                        filtered["category"] = draft.category
                        filtered["ticker"] = draft.ticker
                        filtered["asset_class"] = draft.asset_class
                        filtered["shares_delta"] = draft.shares_delta
                        filtered["price_per_share"] = draft.price_per_share
                        filtered["fee"] = draft.fee
                        filtered["cost_basis_delta"] = float(
                            draft.cost_basis_delta if draft.cost_basis_delta is not None else 0.0
                        )
                        filtered["transfer_account_id"] = draft.transfer_account_id
                        filtered["transfer_tx_id"] = draft.transfer_tx_id
                        filtered["reconciled"] = 1 if draft.reconciled else 0
                        filtered["is_split"] = 1 if draft.is_split else 0
                        filtered["entry_source"] = draft.entry_source
                        filtered["reconcile_status"] = draft.reconcile_status
                        filtered["superseded_by_tx_id"] = draft.superseded_by_tx_id
                        filtered["reconcile_bridge_window"] = draft.reconcile_bridge_window
                        filtered["memo"] = draft.memo
                        filtered["external_id"] = draft.external_id
                        filtered["raw_statement_fingerprint"] = draft.raw_statement_fingerprint
                        filtered["raw_statement_amount"] = draft.raw_statement_amount

                        explicit_fp = draft.fingerprint
                        if explicit_fp:
                            filtered["fingerprint"] = explicit_fp
                            seen_tx_fingerprints.add(explicit_fp)
                        else:
                            fp, _, _ = _disambiguate_backup_tx_fingerprint(
                                draft,
                                seen_tx_fingerprints,
                            )
                            filtered["fingerprint"] = fp

                    col_tuple = tuple(filtered.keys())
                    batches_by_cols.setdefault(col_tuple, []).append([filtered[c] for c in col_tuple])
                    inserted += 1

                if tbl == "transactions" and inserted > 0:
                    update_progress(
                        f"Saving {inserted:,} transactions to SQLite…",
                        current=inserted,
                        total=total_tbl_records,
                        phase="backup_import",
                    )
                for col_tuple, param_rows in batches_by_cols.items():
                    placeholders = ", ".join("?" for _ in col_tuple)
                    col_sql = ", ".join(col_tuple)
                    conn.executemany(
                        f"INSERT INTO {tbl} ({col_sql}) VALUES ({placeholders})",
                        param_rows,
                    )
                if tbl == "portfolio_sleeves" and preserve_existing_sleeves:
                    row_counts[tbl] = int(conn.execute("SELECT COUNT(*) AS c FROM portfolio_sleeves").fetchone()["c"])
                else:
                    row_counts[tbl] = inserted

            seed_canonical_categories_in_conn(conn, system_only=False)
            ensure_all_observed_categories_in_rules_in_conn(conn, now_iso=now)
            if merge_cat_rules_mode or preserve_existing_cat_rules:
                row_counts["category_rules"] = int(
                    conn.execute("SELECT COUNT(*) AS c FROM category_rules").fetchone()["c"]
                )

            if normalized_spot_prices:
                upsert_archive_spot_prices_in_conn(conn, normalized_spot_prices)

            conn.execute(
                """
                UPDATE user_profile
                SET retirement_return_basis = 'auto'
                WHERE id = 1
                  AND EB_LOWER(TRIM(COALESCE(retirement_return_basis, ''))) LIKE 'saved:%'
                  AND SUBSTR(TRIM(retirement_return_basis), 7) NOT IN (SELECT id FROM saved_strategies)
                """
            )
            rep_ss_id_remap: Dict[str, str] = {}
            if (
                preserve_existing_saved_strategies
                and newly_inserted_secondary_pids
                and isinstance(tables_in.get("saved_strategies"), list)
            ):
                dest_ss_by_name = {
                    normalize_text_key(r["name"]): str(r["id"])
                    for r in conn.execute("SELECT id, name FROM saved_strategies").fetchall()
                }
                for ss_r_in in tables_in.get("saved_strategies") or []:
                    if isinstance(ss_r_in, dict):
                        in_ss_id = str(ss_r_in.get("id") or "").strip()
                        in_ss_nm = normalize_text_key(ss_r_in.get("name") or "")
                        if in_ss_id and in_ss_nm in dest_ss_by_name:
                            rep_ss_id_remap[in_ss_id] = dest_ss_by_name[in_ss_nm]
            _reconcile_portfolio_saved_strategy_sources_in_conn(
                conn,
                ss_id_remap=rep_ss_id_remap,
                remap_target_pids=newly_inserted_secondary_pids if preserve_existing_portfolios else None,
            )

            if not is_moneydance_src and not is_replace_accts_only:
                conn.execute("DELETE FROM market_ticker_backfill_status")
                conn.execute("DELETE FROM intraday_quotes")
                conn.execute("DELETE FROM intraday_session_bars")
            raw_backfill_status = state_dict.get("market_ticker_backfill_status") or []
            if isinstance(raw_backfill_status, list) and raw_backfill_status:
                mp_min_by_sym = {
                    str(r["sym"]): str(r["min_dt"] or "")
                    for r in conn.execute(
                        "SELECT UPPER(TRIM(ticker)) AS sym, MIN(substr(price_date, 1, 10)) AS min_dt FROM market_prices WHERE COALESCE(source, 'eod') = 'eod' GROUP BY UPPER(TRIM(ticker))"
                    ).fetchall()
                }
                bf_rows_to_insert: List[Tuple[str, str, str, str, str]] = []
                for bf_rec in raw_backfill_status:
                    if not isinstance(bf_rec, dict):
                        continue
                    bf_sym = str(bf_rec.get("ticker") or "").strip().upper()
                    bf_st = str(bf_rec.get("status") or "").strip().lower()
                    if not bf_sym or bf_st not in ("backfilled", "unavailable"):
                        continue
                    bf_earliest = str(bf_rec.get("earliest_fetched_date") or "").strip()[:10]
                    if bf_st == "backfilled":
                        cur_min = mp_min_by_sym.get(bf_sym, "")
                        if not cur_min or (bf_earliest and cur_min > bf_earliest):
                            continue
                    bf_rows_to_insert.append(
                        (
                            bf_sym,
                            bf_st,
                            bf_earliest,
                            str(bf_rec.get("detail") or ""),
                            str(bf_rec.get("updated_at") or now),
                        )
                    )
                if bf_rows_to_insert:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO market_ticker_backfill_status (
                            ticker, status, earliest_fetched_date, detail, updated_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        bf_rows_to_insert,
                    )

            now = utc_now_iso()
            mutation_label = "moneydance_import" if is_moneydance_src else "backup_import"
            sys_row = conn.execute("SELECT id, state_revision FROM system_state WHERE id = 1").fetchone()
            if not sys_row:
                conn.execute(
                    """
                    INSERT INTO system_state (
                        id, state_revision, last_mutation_type, last_mutation_at,
                        last_market_poll_at, last_projection_poll_at, app_version, migrated_at, created_via_mcp
                    ) VALUES (1, ?, ?, ?, '', ?, ?, '', ?)
                    """,
                    (max(1, prev_rev + 1), mutation_label, now, now, APP_VERSION, prev_created_via_mcp),
                )
            elif int(sys_row["state_revision"]) <= prev_rev:
                conn.execute(
                    "UPDATE system_state SET state_revision = ?, last_mutation_type = ?, last_mutation_at = ?, app_version = ? WHERE id = 1",
                    (prev_rev + 1, mutation_label, now, APP_VERSION),
                )
            else:
                conn.execute(
                    "UPDATE system_state SET app_version = ? WHERE id = 1",
                    (APP_VERSION,),
                )

            if not conn.execute("SELECT id FROM user_profile WHERE id = 1").fetchone():
                conn.execute("INSERT INTO user_profile (id, updated_at) VALUES (1, ?)", (now,))
                if preserve_existing_profile:
                    row_counts["user_profile"] = 1
            has_imported_accts = int(row_counts.get("accounts", 0)) > 0 or bool(
                conn.execute("SELECT 1 FROM accounts LIMIT 1").fetchone()
            )
            prof_cfg_row = conn.execute(
                "SELECT profile_configured FROM user_profile WHERE id = 1"
            ).fetchone()
            if has_imported_accts or (prof_cfg_row and int(prof_cfg_row["profile_configured"] or 0) == 1):
                conn.execute("UPDATE user_profile SET onboarding_completed = 1 WHERE id = 1")
    except ValueError:
        raise
    except (sqlite3.Error, TypeError, KeyError) as exc:
        raise ValueError(f"Invalid backup JSON data: {exc}") from exc

    return row_counts


__all__ = [
    "BACKUP_EXPORT_TABLES",
    "BACKUP_SCHEMA_MIGRATORS",
    "BACKUP_SCHEMA_VERSION",
    "CURRENT_BACKUP_SCHEMA_REVISION",
    "export_backup_dict",
    "import_backup_dict",
    "migrate_backup_dict",
    "upsert_archive_spot_prices_in_conn",
    "validate_backup_iso_date_field",
]
