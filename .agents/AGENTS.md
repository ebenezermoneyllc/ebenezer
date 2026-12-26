# Project-Scoped Rules & Behavioral Constraints (Ebenezer Money)

## Rule & Knowledge Placement Hierarchy Mandate

0. **Rule & Knowledge Placement Hierarchy Mandate**:
   - **Strict Scope Separation**: Keep `AGENTS.md` universal and `< 15,000` bytes (`20,000`-byte hard test cap). Route domain schemas, runbooks, and invariants to `.agents/skills/<domain>/` (zero DOM ID or CSS-selector inventories):
     * **Architecture, Directory Map, SQLite Schema (`category_rules`), CapEx & Register** -> [architecture_overview](file://.agents/skills/architecture_overview/SKILL.md)
     * **Coding Standards, SemVer, Math Invariants & Four-Phase RAAP** -> [coding_standards](file://.agents/skills/coding_standards/SKILL.md)
     * **Git Workflow, Branching & Local Commit Guardrails** -> [git_workflow](file://.agents/skills/git_workflow/SKILL.md)
     * **GUI, Log-Scale Cones, Responsive Browser Geometry & Jargon Guard** -> [gui_testing](file://.agents/skills/gui_testing/SKILL.md)
     * **Local Runtime, Ingestion, Polling & Snapshot Operations** -> [operational_manual](file://.agents/skills/operational_manual/SKILL.md)
     * **Frontend CSS Layout, Dialogs, Container Queries & Live Sync** -> [performance_tuning](file://.agents/skills/performance_tuning/SKILL.md)
     * **Portfolio Strategy Sleeves, Trend Rules (MA/SMA/MMA) & Monte Carlo** -> [portfolio_simulation](file://.agents/skills/portfolio_simulation/SKILL.md)
     * **Statutory Tax (OBBBA, ACA, IRMAA, RMD, SEPP), Bellman DP & 5-Stage Lifecycle** -> [retirement_tax_engine](file://.agents/skills/retirement_tax_engine/SKILL.md)
     * **Documentation & Domain Skill Sync** -> [self_documentation](file://.agents/skills/self_documentation/SKILL.md)
     * **Visual Tokens (`viz_config.py`), Zero Raw Hex in JS, Popovers & Typography** -> [visual_guidelines](file://.agents/skills/visual_guidelines/SKILL.md)
   - **Code Placement & Narrowed Doc Sync**: Check [`DESIGN.md`](file://DESIGN.md) and [architecture_overview](file://.agents/skills/architecture_overview/SKILL.md#3-repository-directory--key-files-mapping) before creating files. Sync `DESIGN.md`/`SKILL.md` **only** on architecture, schema/migration, public API/backup/CSV, security/packaging, module-layout, or math/statutory changes—never for routine fixes, UI tweaks, refactors, or tests ([self_documentation](file://.agents/skills/self_documentation/SKILL.md)).

---

## Core Architectural, Data & Concurrency Guardrails

1. **Standalone Architecture, Backup-Before-Edit & Clear Defaults**:
   - **100% Self-Contained**: Keep runtime, DB, finance, and UI code in `ebenezer/*` with zero external repo dependencies, routing user data via `get_default_data_dir()` and assets via `ebenezer/data/*`.
   - **Backup Before Schema/Importer Edits**: Back up active `.db` files (or export `ebenezer_backup_v1` JSON) before editing SQLite DDL, importers, or batch mutations, and test in `tmp_path`.
   - **Plain-English Strategy & Tax Controls**: Default sleeves to Buy & Hold (`"none"`) and explain rules (`MA`, `SMA`, `MMA`), guardrails, and tax controls in plain English.

2. **Multi-User SQLite WAL, Atomic Row-Level CRUD & Optimistic Concurrency**:
   - Every connection in [`ebenezer/db/connection.py`](file://ebenezer/db/connection.py) (`get_db_connection`) MUST run `PRAGMA busy_timeout=10000; PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;` and register `EB_LOWER`.
   - Writes (`write=True`) MUST hold `DB_WRITE_LOCK`, run atomic row-level SQL, increment `version = version + 1` (`ConflictError` / `HTTP 409` on stale `expected_version`), and call `bump_state_revision`. `0.10.0` is the clean baseline (`0` pre-`0.10.0` migrations).

3. **Read-Only Ingestion, Non-Prescriptive Boundary & SHA-256 Deduplication**:
   - Strictly read-only imports (`CSV`/`TSV`, `OFX`/`QFX`, `Moneydance`, `Quicken`, `SimpleFIN` via [`ebenezer/canonical_import.py`](file://ebenezer/canonical_import.py), [`ebenezer/ingestion.py`](file://ebenezer/ingestion.py), [`ebenezer/moneydance_import.py`](file://ebenezer/moneydance_import.py)); zero trade execution or ACH/write APIs.
   - **Simulation & Factual Telemetry Only**: Report register facts and forward simulations conditioned on user assumptions; NEVER emit buy/sell orders, security picks, or tax-filing directives.
   - Stamp a `UNIQUE` SHA-256 `fingerprint` (`compute_transaction_fingerprint`) on every `transactions` row, plus immutable `raw_statement_fingerprint` + `raw_statement_amount` on downloaded rows.

4. **Zero-Hardcoding, Zero-Fallback, Zero-Truncation, Single SQLite Attribution & Pure Register**:
   - Never hardcode simulation outputs or use `item.get(key, dummy_fallback)` to mask missing fields (fail fast with `ValueError`/`RuntimeError`). Slice multi-asset comparisons to the common empirical overlap (`sample_basis_badge`).
   - **Single SQLite Attribution & Zero Duplicate Tagging**: Store every domain/user classification (category `flow_group`, `tax_group`, `is_system`, account tax/owner flags) in 1 canonical SQLite table (`category_rules`, `accounts`) with zero parallel Python/JS category sets and zero duplicate synonym keys (normalizing import aliases strictly at ingestion/restore boundaries).
   - **Zero Data Truncation**: UI flags (`LIMIT`, `per_account_limit`, `.slice()`, `lightweight`) bound only rendered rows—NEVER truncate/sample rows behind balances, basis, returns, cash flows, taxes, reconciliation, exports, or counts (`total_count`, `superseded_transaction_count`, `hidden_after_end_count`).
   - **Zero Silent Stale Quotes & Zero Disk Price Cache**: Ship zero stock/ETF `.gz` files in `ebenezer/data/` (`tests/fixtures/real_eod_prices.json.gz` via `EBENEZER_OFFLINE_EOD_PATH` is test-only), store settled NYSE closes (`<= 16:20`/`13:20 ET`) in `market_prices` (`COALESCE(source, 'eod') = 'eod'`) isolated from `intraday_quotes`/`intraday_session_bars`, surface `market_price_freshness` (stale `Today's ±` -> `None`/`—`, `tx_date > max_eod_date` -> register `price_per_share`, `0`-EOD -> `requires_initial_eod_sync`), and fetch guide series in memory (except `pre2000_tb3ms_yields.json` `≤ 1999-12` and `sp500_historical_top10_constituents.json`).
   - **First-Principles Parsimony & `1%` Materiality Gate**: Derive answers from register rows (`accounts.owner`, `transactions`, `transaction_splits`) with zero shadow overrides, zero non-`$0` defaults, and zero per-field `$0` fallbacks (`has_partner=True` strictly on `MFJ`; `MFS`/`Single`/`HOH` fold to 1 filer). Keep register/split/reconcile `$0.01`-exact; on forward projections, fix `≥ 1%` errors directly, raise `< 1%` items in review without auto-fixing, and mark declined items `# Intentional simplification (<1% impact): ...` ([coding_standards](file://.agents/skills/coding_standards/SKILL.md)).

5. **Canonical 64-Bit Python Financial Math & Declarative `config.py`**:
   - Run 100% of financial, CapEx, trend, cone, and tax math in 64-bit Python (`ebenezer/finance/*` + `ebenezer/capex_engine.py`). Keep `ebenezer/config.py` declarative, and restrict `ebenezer/static/js/**/*.js` to DOM state, API transport, modals, and rendering.

6. **Single-Worker ASGI Mandate**:
   - Run Uvicorn single-process (`--workers 1` in `ebenezer/desktop.py` and `Dockerfile`) so `DB_WRITE_LOCK` and the `lifespan` scheduler share 1 address space.

7. **Sample & Backup Files & Zero Hardcoded Demo Data**:
   - Load demo/test datasets strictly from `ebenezer_backup_v1` JSONs ([`ebenezer/data/samples/demo_data.json`](file://ebenezer/data/samples/demo_data.json), `tests/fixtures/samples/*.json`) built by [`scripts/build_sample_fixtures.py`](file://scripts/build_sample_fixtures.py); never hardcode demo inputs (`tests/test_sample_files.py`).

---

## Voice, Formatting, Fact-Checking & Mathematical Notation Guardrails

8. **Zero-Hallucination & Two-Step "Write-Then-Verify"**:
   - Verify every number, threshold, variable, route, and payload key against Python source and live outputs. Keep `📌 **Summary & Key Takeaways**` to **3–4 bullets max** (1–2 sentences each, defining variables inline).

9. **Anti-AI Writing Style, Plain-English Questions & Banned Terminology**:
   - Write in direct 1st-person singular (`"I"`—never `"we"`/`"our"`) with 1–3 sentence paragraphs. Before `ask_question` / `/grill-me`, explain the trade-off in 2–3 plain-English sentences with a `$` example and jargon-free labels. **2026 Context**: *Fed Chairman Kevin Warsh*.
   - Ban LLM clichés (*delve, testament, landmark, decisively, robust, tapestry, beacon, paramount, holistic, multifaceted, game-changer, whipsaw drag, demystify, furthermore, moreover, ultimately*), transition adverbs (*Crucially, Notably, Importantly, Conversely, Consequently, Intriguingly, Fundamentally, Undeniably*), `"not just X—it is Y"`, presenter signposts, and structural AI tells (symmetrical `- Label:` bullet walls, brochure headers, repeated `"zero X, zero Y"` triplets, mid-sentence em-dash overuse).
   - **Banned Terms** across UI, tooltips, comments, and docs ([coding_standards](file://.agents/skills/coding_standards/SKILL.md#2-quantitative-voice--formatting-standards)): ❌ *research-grade*, ❌ *regime / market regime*, ❌ *deep-dive*, ❌ *real-time* (EOD/polled), ❌ *tactical dispatches*, ❌ *systematic/trend/strategy overlay*, ❌ *quantitative/mathematical framework*, ❌ *structural* (trend/returns), ❌ *secular* (`< 10` yrs), ❌ *arbitrage / tax arbitrage*, ❌ *Simple Moving Average* (`SMA` = **Single Moving Average (SMA)**; `MMA` = **Multi-Moving Average (MMA)**; `MA` = **50/200-Day Moving Average**).

10. **Universal Unicode Math, Currency & Zero-LaTeX Rule**:
    - Reserve single `$` strictly for currency (`$100,000`, `$50,000/yr`). Forbid LaTeX (`\(`, `\)`, `\[`, `\]`, `$$`, `$...$`, `\approx`, `\frac`) across Markdown, HTML, tooltips, and chat; use native Unicode (`≈`, `×`, `÷`, `²`, `¹⁰`, `≤`, `≥`, `μ`, `σ`, `±`, `√`, `·`, `Δ`, `Σ`, `g ≈ μ - σ² / 2`).

---

## Code Hygiene, Testing & Version Control Guardrails

11. **Zero Unused Imports, Single Canonical Keys & SPDX License Gate**:
    - Prune unused imports via `.venv/bin/python -m autoflake --in-place --remove-all-unused-imports --ignore-init-module-imports <file>` (skip `__init__.py`) and expose each metric under 1 canonical key with zero aliases.
    - When `tests/test_license_compliance.py` is present, verify any third-party `import`, `pyproject.toml`/`requirements.lock` entry, or vendored asset against Ebenezer Money LLC's permissive allowlist (banning `GPL`/`AGPL`/`LGPL`/`SSPL`/non-commercial) and update [`docs/THIRD_PARTY_LICENSES.md`](file://docs/THIRD_PARTY_LICENSES.md) in the same commit.

12. **Hermetic Sandbox, `user_today` vs. `eastern_today` Clocks, Corner Grids & `100×` Unit Sanity**:
    - Isolate `EBENEZER_DATA_DIR`, `EBENEZER_DB_PATH`, and `EBENEZER_SNAPSHOT_PATH` to `tmp_path` ([`tests/conftest.py`](file://tests/conftest.py)) with zero `~/.ebenezer` or network access; resolve household calendar/tax-year dates via `user_today(user_timezone)` and NYSE sessions/EOD settlement via `eastern_today()` (`utc_now_iso()` strictly for ISO audit timestamps).
    - Assert independent `ebenezer.finance.*` / `capex_engine` / JSON oracles across **extremal corners** (`{0.0, 0.5, 1.0}` on `taxable_basis_pct`, `cash_percent_cash`, `slippage`, min/max ages), **all household modes** (`MFJ`, single-filer `MFS`/`Single`/`HOH` folding residual `person_2`/`joint`, survivor transition), and **`100×` rate-unit checks** (`state_tax_rate=4.4` vs. `0.044`).

13. **Workspace `.venv`, 3-Tier Test Runner (`dev` / `--gui` / `--release`) & `N − 2` Core Parallelism**:
    - Run `.venv/bin/python` and `.venv/bin/pytest` across **all but 2 CPU cores** (`-n $((CORES - 2)) --dist worksteal` via `scripts/run_affected_tests.py`; never single-threaded on multi-test suites).
    - **3-Tier Segregation**: (a) **Backend dev** (`run_affected_tests.py`); (b) **UI gate** (`run_affected_tests.py --gui` once at **final** completion when UI files change, or `--gui-only` if Tier 1 passed); (c) **Pre-release gate** (`run_affected_tests.py --release`) before SemVer releases/migrations or on request.
    - Fix `50+`-file sweep failures via `pytest --lf -n $((CORES - 2)) --dist worksteal` + edited tests (zero duplicate Auditor sweeps), re-check disk diffs after IDE saves, and include this in subagent prompts.

14. **Non-Blocking Delegation (`Workspace="inherit"`), Disk Check & IDE `Accept`/`Reject` Safety**:
    - **4-Tier Routing** ([git_workflow](file://.agents/skills/git_workflow/SKILL.md)): (1) inline (`≤ 3` files); (2) **1 `self` Builder + 1 read-only `self` Verifier (`Workspace="inherit"`)** for features & Step 2 fixes; (3) **staged `run_workflow` (`type_name="self"`)** for RC audits or **`/teamwork` (`Workspace="inherit"`)** for greenfield builds; (4) **`Workspace="share"`** strictly for `2+` disjoint writers (`0` spine files). Check `git status -s` first.
    - Never auto-commit on `main` (`Workspace="inherit"`) in the same turn as edits unless asked, and never `kill` a `Workspace="share"` subagent right after merge (leave idle at `0` cost so IDE `Accept`/`Reject` paths stay valid).
    - **Per-Commit `PATCH` Bump & `CHANGELOG.md`**: On tracked repo changes, bump `PATCH` (`+1`) in `ebenezer/__init__.py` (+ `README.md`) and prepend `CHANGELOG.md` once per uncommitted batch (`git diff HEAD -- ebenezer/__init__.py`; reserve `MINOR` for migrations/releases).

---

## Adversarial Verification & Recursive Audit Guardrails

15. **Zero-Assumed-Completion, Anti-Sycophancy & Exhaustive Audit**:
    - Never open with sycophantic praise; evaluate assumptions skeptically with file/line and numerical proof across every planned item, [`DESIGN.md`](file://DESIGN.md) contract, and UI path.

16. **DRY Single-Algorithm Consolidation, RAAP & Exit Invariant**:
    - **Consolidate duplicate algorithms to 1 canonical function (never align N copies)**: whenever `≥ 2` paths compute or validate the same rule, extract **1 shared function** (keeping separate paths strictly for SQL vs. JS or scalar vs. NumPy tensor kernels, backed by parity tests across the 5 tax engines, `profile` ↔ `what-if` ↔ Settings, `query_transactions` ↔ `register_filter_sort.js`, 4 backup modes, and mid-gesture UI flows per [coding_standards](file://.agents/skills/coding_standards/SKILL.md)).
    - Run the 5-probe audit of `git diff HEAD` ([coding_standards: Section 3](file://.agents/skills/coding_standards/SKILL.md#3-four-phase-mathematical-statutory--end-to-end-architectural-audit-protocol-raap), applying Rule 0's narrowed doc-sync triggers); exit on Pass 1 (`0` edits) only if **0 material defects** exist, else fix, add AST/differential tests, run `scripts/run_affected_tests.py`, and repeat Pass `K + 1` until **0 new defects, 0 edits, and 100% test passes**, then print the **Convergence Ledger**.
