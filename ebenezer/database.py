"""
Backward-compatible SQLite WAL repository public facade for Ebenezer Money.

All domain implementations live in the acyclic `ebenezer.db.*` submodules:
  - `ebenezer.db.connection`
  - `ebenezer.db.profile_and_quotes`
  - `ebenezer.db.categories_and_payees`
  - `ebenezer.db.accounts_and_portfolios`
  - `ebenezer.db.transactions`
  - `ebenezer.db.statement_import_matching`
  - `ebenezer.db.transactions_bulk_and_onboarding`
  - `ebenezer.db.reconcile_and_capex`
  - `ebenezer.db.opening_and_restore`
  - `ebenezer.db.capex_repository`
  - `ebenezer.db.buckets_and_history`
  - `ebenezer.db.cashflow_telemetry`
  - `ebenezer.db.backup_validators`
  - `ebenezer.db.backup_io`
  - `ebenezer.db.reports_repository`
  - `ebenezer.db.ss_sweep_repository`
"""

import logging
import sqlite3

from ebenezer.config import APP_VERSION, get_default_db_path
from ebenezer.db.accounts_and_portfolios import (
    compute_account_ledgers, create_account, create_portfolio, create_saved_strategy,
    delete_account, delete_portfolio, delete_saved_strategy, get_account_csv_mapping,
    get_portfolio, list_accounts, list_portfolio_sleeves, list_portfolios,
    list_saved_strategies, normalize_portfolio_strategy_source,
    record_account_download_metadata, replace_portfolio_sleeves,
    save_account_csv_mapping, update_account, update_portfolio,
)
from ebenezer.db.backup_io import (
    BACKUP_EXPORT_TABLES,
    export_backup_dict, import_backup_dict, upsert_archive_spot_prices_in_conn,
)
from ebenezer.db.backup_validators import (
    BACKUP_SCHEMA_MIGRATORS, BACKUP_SCHEMA_VERSION, CURRENT_BACKUP_SCHEMA_REVISION,
    migrate_backup_dict, parse_strict_json_str,
    reject_non_finite_json_constant, validate_backup_account_row, validate_backup_capex_row,
    validate_backup_category_rule_row, validate_backup_iso_date_field,
    validate_backup_payee_rule_row, validate_backup_report_config_row,
    validate_backup_saved_strategy_row, validate_split_counterpart_links,
)
from ebenezer.db.buckets_and_history import compute_net_worth_history, compute_portfolio_buckets
from ebenezer.db.capex_repository import (
    complete_capex_item, create_capex_item, delete_capex_item, list_capex_items,
    normalize_capex_funding_source, normalize_capex_owner, update_capex_item,
)
from ebenezer.db.cashflow_telemetry import (
    compute_overview_sankey, compute_register_cash_flow_telemetry,
)
from ebenezer.db.categories_and_payees import (
    VALID_PAYEE_MATCH_MODES, VALID_PAYEE_RULE_SOURCES,
    apply_category_consolidation, apply_payee_rules_to_existing_transactions,
    create_category_rule, default_spend_tier_for_category, delete_category_rule,
    delete_payee_rule, format_category_display_label, infer_standard_expense_category_and_tier,
    list_category_rules, list_payee_autocomplete_suggestions, list_payee_rules,
    match_payee_rule, normalize_category_key, normalize_payee_match_pattern,
    preview_category_consolidation, spend_tier_for_unselected_account_type,
    unselected_account_category, update_category_rule, update_payee_rule,
    upsert_category_rule, upsert_payee_rule,
)
from ebenezer.db.connection import (
    DB_SCHEMA_MIGRATIONS, DB_WRITE_LOCK, ConflictError, DatabaseVersionError,
    bump_state_revision, checkpoint_database_wal, compute_transaction_fingerprint,
    create_pre_migration_backup, get_active_user_timezone, get_db_connection,
    get_external_source_flags, get_system_state, init_database,
    is_mcp_writable_db_file, mcp_demo_write_scope,
    update_polling_timestamp, utc_now_iso,
)
from ebenezer.db.opening_and_restore import restore_transaction, set_account_opening_setup
from ebenezer.db.profile_and_quotes import (
    get_latest_and_prev_ticker_prices, get_market_strip_quotes,
    get_user_profile, normalize_intraday_poll_interval, update_user_profile,
    validate_gdrive_sync_path,
)
from ebenezer.db.reconcile_and_capex import (
    SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING,
    preview_account_reconcile, reconcile_account,
)
from ebenezer.db.reports_repository import (
    delete_report_config, get_report_config, list_report_configs, upsert_report_config,
)
from ebenezer.db.ss_sweep_repository import (
    delete_ss_sweep_record, get_saved_ss_sweeps, upsert_ss_sweep_record,
)
from ebenezer.db.statement_import_matching import import_statement_transaction
from ebenezer.db.transactions import (
    VALID_TX_SORT_COLUMNS, VALID_TX_SORT_DIRS,
    build_inline_transaction_patch_result, create_transaction, delete_transaction,
    list_transactions, query_transactions, update_transaction,
)
from ebenezer.db.transactions_bulk_and_onboarding import (
    bulk_delete_transactions, bulk_update_transactions, create_quick_start_accounts_batch,
)

logger = logging.getLogger("ebenezer.database")

__all__ = [
    "APP_VERSION", "BACKUP_EXPORT_TABLES", "BACKUP_SCHEMA_MIGRATORS",
    "BACKUP_SCHEMA_VERSION", "CURRENT_BACKUP_SCHEMA_REVISION", "ConflictError",
    "DB_SCHEMA_MIGRATIONS", "DB_WRITE_LOCK", "DatabaseVersionError",
    "SKIPPED_PERIOD_BALANCE_ADJUSTMENT_WARNING", "VALID_PAYEE_MATCH_MODES",
    "VALID_PAYEE_RULE_SOURCES", "VALID_TX_SORT_COLUMNS", "VALID_TX_SORT_DIRS",
    "apply_category_consolidation", "apply_payee_rules_to_existing_transactions",
    "build_inline_transaction_patch_result", "bulk_delete_transactions",
    "bulk_update_transactions", "bump_state_revision", "checkpoint_database_wal",
    "complete_capex_item",
    "compute_account_ledgers", "compute_net_worth_history", "compute_overview_sankey",
    "compute_portfolio_buckets", "compute_register_cash_flow_telemetry",
    "compute_transaction_fingerprint", "create_account", "create_capex_item",
    "create_category_rule", "create_portfolio", "create_pre_migration_backup",
    "create_quick_start_accounts_batch", "create_saved_strategy", "create_transaction",
    "default_spend_tier_for_category", "delete_account", "delete_capex_item",
    "delete_category_rule", "delete_payee_rule", "delete_portfolio",
    "delete_report_config", "delete_saved_strategy", "delete_ss_sweep_record", "delete_transaction",
    "export_backup_dict", "format_category_display_label", "get_account_csv_mapping",
    "get_active_user_timezone", "get_db_connection", "get_default_db_path",
    "get_external_source_flags", "get_latest_and_prev_ticker_prices",
    "get_market_strip_quotes", "get_portfolio", "get_report_config",
    "get_saved_ss_sweeps", "get_system_state", "get_user_profile",
    "import_backup_dict", "import_statement_transaction",
    "infer_standard_expense_category_and_tier", "init_database",
    "is_mcp_writable_db_file", "list_accounts",
    "list_capex_items", "list_category_rules",
    "list_payee_autocomplete_suggestions",
    "list_payee_rules", "list_portfolio_sleeves", "list_portfolios",
    "list_report_configs",
    "list_saved_strategies", "list_transactions", "logger", "match_payee_rule",
    "mcp_demo_write_scope", "migrate_backup_dict",
    "normalize_capex_funding_source", "normalize_capex_owner", "normalize_category_key",
    "normalize_intraday_poll_interval", "normalize_payee_match_pattern",
    "normalize_portfolio_strategy_source",
    "parse_strict_json_str", "preview_account_reconcile",
    "preview_category_consolidation", "query_transactions",
    "reconcile_account", "record_account_download_metadata",
    "reject_non_finite_json_constant", "replace_portfolio_sleeves", "restore_transaction",
    "save_account_csv_mapping", "set_account_opening_setup",
    "spend_tier_for_unselected_account_type", "sqlite3", "unselected_account_category",
    "update_account", "update_capex_item", "update_category_rule", "update_payee_rule",
    "update_polling_timestamp", "update_portfolio", "update_transaction",
    "update_user_profile", "upsert_archive_spot_prices_in_conn", "upsert_category_rule",
    "upsert_payee_rule", "upsert_report_config", "upsert_ss_sweep_record",
    "utc_now_iso", "validate_backup_account_row",
    "validate_backup_capex_row", "validate_backup_category_rule_row",
    "validate_backup_iso_date_field", "validate_backup_payee_rule_row",
    "validate_backup_report_config_row", "validate_backup_saved_strategy_row",
    "validate_gdrive_sync_path",
    "validate_split_counterpart_links",
]
