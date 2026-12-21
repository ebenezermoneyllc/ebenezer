---
name: self_documentation
description: Rules for architecture-level documentation maintenance, contract-scoped DESIGN.md synchronization, and domain-scoped skill curation in Ebenezer Money.
---

# Architecture-Level Documentation & Knowledge Maintenance

I follow these rules to keep Ebenezer Money's architectural specifications and domain skills concise, accurate, and free of fragile UI selector inventories.

---

## 1. Narrowed Same-Turn Synchronization Triggers

* **When to Update `DESIGN.md` or `SKILL.md`**: Update architecture and domain documentation in the same turn **ONLY** when a change alters one of the following contracts:
  1. **System Architecture or Top-Level Module Layout**: Adding, removing, or splitting top-level Python packages/modules (`ebenezer/*`, `ebenezer/db/*`, `ebenezer/finance/*`) or top-level frontend bundles (`ebenezer/static/js/*`), updating the single module map in [`architecture_overview/SKILL.md`](../architecture_overview/SKILL.md).
  2. **SQLite Schema or Migrations**: Changing DDL tables, columns, indexes, `PRAGMA` invariants, or `DB_SCHEMA_MIGRATIONS` in [`ebenezer/db/connection.py`](../../../ebenezer/db/connection.py).
  3. **Public HTTP API, Backup, or Statement Import Contracts**: Changing REST endpoints/payload schemas, `ebenezer_backup_v1` (`docs/BACKUP_JSON_SPEC.md`), CSV/TSV profiles (`docs/CSV_IMPORT_SPEC.md`), or `CanonicalStatementBatch` boundaries.
  4. **Security, Network, Polling, or Packaging Boundaries**: Changing loopback/Origin/CSP headers, upload caps, SSRF/secrets protections, NYSE settlement/polling schedules, or `Dockerfile` container configuration.
  5. **Core Financial or Statutory Invariants**: Changing OBBBA tax/RMD/ACA/IRMAA/SEPP/QCD rules, Bellman DP objectives, `MA`/`SMA`/`MMA` execution math, or `viz_config.py` top-level token groups.
* **Explicit Non-Triggers (Do NOT Edit Docs)**: Routine bug fixes, UI copy/layout/CSS/selector/dialog tweaks, internal helper extractions/renames within existing modules, and adding, renaming, or deleting `tests/test_*.py` files do **NOT** trigger edits to [`DESIGN.md`](../../../DESIGN.md) or `.agents/skills/*/SKILL.md`. Behavior tests in `tests/` are the authoritative source of truth for DOM element IDs, `[data-*]` attributes, and individual test files.
* **Zero DOM/Selector Inventories**: Never list hyphenated DOM element IDs, `[data-*]` attribute selectors, CSS class inventories, or fragile test-file counts inside `DESIGN.md` or `.agents/skills/*/SKILL.md` (enforced mechanically by `test_architecture_doc_links_and_zero_selector_inventories` in [`tests/test_module_cohesion_and_dag.py`](../../../tests/test_module_cohesion_and_dag.py)).

---

## 2. Domain Routing & Link Integrity

* **Strict Scope Separation**: Keep top-level [`.agents/AGENTS.md`](../../AGENTS.md) strictly `< 15,000` bytes and universal. Route domain-specific contracts to their authoritative skill:
  * **System Architecture, Authoritative Module Map, SQLite Schema & Register Topology** -> [architecture_overview](../architecture_overview/SKILL.md)
  * **Coding Standards, Financial Math Invariants & Four-Phase Adversarial Audit** -> [coding_standards](../coding_standards/SKILL.md)
  * **Git Workflow, Local Branching/Commits & Remote Guardrails** -> [git_workflow](../git_workflow/SKILL.md)
  * **GUI, 7-Tab Behavioral Contracts, Log-Scale Cones & Browser Geometry** -> [gui_testing](../gui_testing/SKILL.md)
  * **Local Runtime, Ingestion, Polling & Snapshot Sync Operations** -> [operational_manual](../operational_manual/SKILL.md)
  * **Frontend Performance, Responsive Container Queries & Live Sync** -> [performance_tuning](../performance_tuning/SKILL.md)
  * **Portfolio Simulation, Next-Day Open Trend Rules (MA/SMA/MMA) & Monte Carlo** -> [portfolio_simulation](../portfolio_simulation/SKILL.md)
  * **Statutory Tax Optimization (OBBBA, ACA, IRMAA, RMD, SEPP) & 5-Stage Lifecycle** -> [retirement_tax_engine](../retirement_tax_engine/SKILL.md)
  * **Visual Tokens (`viz_config.py`), Zero Raw Hex in JS, Popovers & Typography** -> [visual_guidelines](../visual_guidelines/SKILL.md)
* **New Subsystems & Zero Dead Links**: If a brand-new subsystem is added outside existing skills, create `.agents/skills/<domain>/SKILL.md` and register its link in `.agents/AGENTS.md`. Every `file://` and relative Markdown link across `DESIGN.md`, `docs/*.md`, `.agents/AGENTS.md`, and `.agents/skills/*/SKILL.md` must resolve to an existing file on disk.

---

## 3. Third-Party License & Dependency Compliance Ledger (`docs/THIRD_PARTY_LICENSES.md`)

* **Same-Commit Dependency & Stdlib Gate**: [`docs/THIRD_PARTY_LICENSES.md`](../../../docs/THIRD_PARTY_LICENSES.md) serves as an exact legal and SPDX inventory (including Table 4 for every Python standard-library module imported across `ebenezer/`, `scripts/`, and `tests/`). Whenever adding or removing a third-party or stdlib Python `import` across `ebenezer/`, `scripts/`, or `tests/`, editing [`pyproject.toml`](../../../pyproject.toml) or [`requirements.lock`](../../../requirements.lock), or vendoring an asset into `ebenezer/static/vendor/` or `tests/fixtures/`, verify upstream license compatibility and update [`docs/THIRD_PARTY_LICENSES.md`](../../../docs/THIRD_PARTY_LICENSES.md) in the same commit so `tests/test_license_compliance.py` passes 100%.
