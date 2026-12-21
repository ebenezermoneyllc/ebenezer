"""
Modular SQLite WAL repository package for Ebenezer Money.

Import directly from domain submodules (`ebenezer.db.connection`,
`ebenezer.db.profile_and_quotes`, `ebenezer.db.categories_and_payees`,
`ebenezer.db.accounts_and_portfolios`, `ebenezer.db.transactions`,
`ebenezer.db.buckets_and_history`, `ebenezer.db.reconcile_and_capex`,
`ebenezer.db.backup_validators`, `ebenezer.db.backup_io`,
`ebenezer.db.cashflow_telemetry`), or use `ebenezer.database` as the
public re-export facade (`BACKUP_SCHEMA_VERSION`, `CURRENT_BACKUP_SCHEMA_REVISION`,
`BACKUP_SCHEMA_MIGRATORS`, `migrate_backup_dict`, `export_backup_dict`, `import_backup_dict`).
"""
