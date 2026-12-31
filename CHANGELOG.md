# Ebenezer Money Changelog

*Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`) — Copyright © 2026 Ebenezer Money LLC.*

I record notable user-facing changes for each public Ebenezer Money release in this file. When upgrading via `git pull`, consult the entries below alongside [`docs/DEPLOYMENT_OPERATIONS.md`](docs/DEPLOYMENT_OPERATIONS.md).

---

## v0.14.2 — TDQS Cross-Parameter Semantics, Return-Shape Completeness & Annotation Non-Redundancy

* **Targeted TDQS Upgrade Across 16 MCP Tools (`ebenezer/mcp/tools_read.py`, `ebenezer/mcp/tools_simulate_and_clone.py`, `tests/test_mcp_server.py`, [`server.json`](server.json))**: Leaving the 5 highest-scoring `4.7–4.9` tools byte-identical so cached evaluations carry forward unchanged, I refined the remaining 16 tool definitions inside the `< 32 KB` `tools/list` budget (`32,651` bytes) to replace redundant `"zero SQLite writes"` claims on `readOnlyHint=true` tools (except dry-run external file validator `validate_import_file`) with concrete ordering, zero-DB/network-I/O, `< 12 KB`/`< 32 KB` payload-sizing, and `reset=true` vs. `destructiveHint=false` disclosures, added cross-parameter interaction semantics, and documented top-level return keys.

---

## v0.14.1 — MCP Tool Definition Quality Score (TDQS) Usage Guidelines & Evergreen Static-Site Copy

* **TDQS Tier-A Usage Guidelines, Sibling Disambiguation & Parameter Semantics (`ebenezer/mcp/tools_read.py`, `ebenezer/mcp/tools_simulate_and_clone.py`, `ebenezer/mcp/tools_import_assist.py`, `tests/test_mcp_server.py`, [`server.json`](server.json))**: I upgraded all `21` MCP tool descriptions and parameter schemas to include explicit `"Use this ...; do not use this for ... (use <sibling> instead)"` boundaries naming `>= 2` sibling tools, clear provenance/redaction/exception disclosures aligned with each tool's inline `annotations`, and cross-parameter constraint semantics inside the `< 32 KB` `tools/list` JSON-RPC budget (`32,431` bytes), backed by automated TDQS assertions in `tests/test_mcp_server.py`.
* **Evergreen Public Static-Site Copy Rule (`scripts/static_site_pages.py`, `ebenezer/templates/index.html`, `.agents/skills/static_site_seo/SKILL.md`, `tests/test_static_demo_build.py`, `README.md`)**: I removed rolling calendar/tax-year qualifiers (`"2026 U.S. retirement tax simulator"`, `"2026 OBBBA"`, and `"2026 Roth tax projections"`) from general marketing prose, headings, `/demo/` `<meta>` tags, and `llms.txt` while keeping the single-source `{STATUTORY_TAX_MODEL_YEAR} Tax Rules` badge under the top-left logo across both static pages and `/demo/`, backed by a permanent evergreen-copy rule and test gate in `tests/test_static_demo_build.py`.

---

## v0.14.0 — MCP Provenance Guard, Multi-Turn Sandbox Builder, Lossless Backup Export & Bundled Demos

* **SQLite `0.14.0` `created_via_mcp` Provenance Guard & Automatic Import Lock-Down (`ebenezer/db/connection.py`, `ebenezer/db/backup_io.py`, `ebenezer/datafile_manager.py`, `ebenezer/ingestion.py`, `ebenezer/ofx_parser.py`, `ebenezer/simplefin_sync.py`, `ebenezer/api_exports_and_imports.py`)**: I added `system_state.created_via_mcp` via forward migration `migrate_to_0_14_0` (writing `<db>.bak.<prior_version>` before upgrading) alongside read-only URI probing (`is_mcp_writable_db_file`). Under `--mcp`, `my_household.db` and every `created_via_mcp = 0` database stay locked under `PRAGMA query_only=ON`, while writes are permitted strictly inside `mcp_clone_write_scope`, `mcp_demo_write_scope`, `mcp_first_boot_scope`, or verified `created_via_mcp = 1` `<data_dir>/files/*.db` sandboxes. External `ebenezer_backup_v1` exports strip `created_via_mcp`, backup restores preserve the target DB's existing flag, `import_sqlite_datafile` and non-MCP datafile creation/duplication force `created_via_mcp = 0`, and any Web UI `CSV`/`TSV`, `OFX`/`QFX`, `SimpleFIN`, or backup import automatically locks the datafile read-only (`created_via_mcp = 0`).
* **Multi-Turn MCP Sandbox Builder & Generalized Demo/Sandbox EOD Seeding (`update_mcp_datafile` in `ebenezer/mcp/tools_simulate_and_clone.py`, `ebenezer/mcp/schemas.py`, `ebenezer/mcp/resources_and_prompts.py`)**: I added `update_mcp_datafile` (`20th` tool) to create or iteratively populate isolated `created_via_mcp = 1` sandboxes (`mcp_sandbox` or `new_name` without touching `my_household.db`), supporting `reset`, `profile_updates`, Day-0 account upserts (`shares` or EOD-derived `market_value`), `transactions`, `capex_items`, `portfolio_sleeves` (`classic_60_40` fallback), and `switch_active`, while generalizing `seed_mcp_writable_eod_if_needed` to seed settled Yahoo Finance EOD quotes on any `created_via_mcp = 1` datafile.
* **3-Tier `< 32 KB` Lossless MCP Backup Export & Web UI Compressed Envelope (`export_mcp_datafile_backup` in `ebenezer/mcp/tools_simulate_and_clone.py`, `ebenezer/mcp/protocol.py`, `ebenezer/db/backup_validators.py`, `ebenezer/moneydance_import.py`, `ebenezer/mcp/tools_import_assist.py`)**: I added `export_mcp_datafile_backup` (`21st` tool, scoped strictly to `created_via_mcp = 1` datafiles with `PermissionError` on `my_household.db`) supporting Tier-1 plain JSON (`<= 22,000` bytes), Tier-2 single-frame `ebenezer_backup_v1_gzip_b64` (`sha256` + `gzip_b64`), Tier-3 deterministic `22,000`-char chunked `ebenezer_backup_v1_gzip_b64_part` reassembly, and restore-safe `--mcp-redact-details` normalization (`$0.01` parity). I also wired `unwrap_compressed_backup_envelope` (`<= 256 MiB` streaming decompression cap + SHA-256 verification) into Web UI backup preview/import and `validate_import_file`.
* **Cold-Boot Bundled Demo Households & Three Extended Read-Only Planning Tools (`ebenezer/mcp/tools_read.py`, `ebenezer/mcp/tools_simulate_and_clone.py`, `ebenezer/finance/ss_claiming_sweep.py`, [`docs/MCP_SERVER_SPEC.md`](docs/MCP_SERVER_SPEC.md), [`server.json`](server.json))**: I expanded the stdio MCP server from `15` to `21` tools (`31` resources and `7` prompts) inside the `< 32 KB` JSON-RPC 2.0 response budget by adding `load_demo_datafile` (plus `bundled_demos` discovery in `list_datafiles` and on-demand `demo_*` materialization via `mcp_demo_write_scope` and DRY sample helpers in `ebenezer/datafile_manager.py`), `get_retirement_and_lifecycle_detail` (real/nominal trajectories, Time-to-FI, `25–45` year SWR readiness matrix, YTD Tax Action Tracker, Monte Carlo P10–P90 survival cones, Sequence-of-Returns crash tests, and 10-year Inherited IRA schedules), `get_categories_and_cashflow_breakdown` (`category_rules` IRS `tax_group` mappings, conserved Cash-Flow Sankey breakdowns, net worth history, saved strategies, and debt payoff timelines), and stateless `analyze_social_security_claiming` (`saved_only`, `key_ages`, and `full_grid` modes across ages `62–70` with worker `stdout → stderr` redirection and zero SQLite writes).

* **Standalone `/mcp/` Landing Page, Glama Entity Links & Package Metadata (`scripts/static_site_pages.py`, `scripts/build_static_demo.py`, `pyproject.toml`, `tests/test_static_demo_build.py`)**: I added a dedicated `/mcp/` static showcase page (linked from the global footer and contextual MCP callouts without cluttering the 7-item top toolbar), wired `SoftwareApplication.sameAs`, `llms.txt`, and visible `"Try in Browser on Glama"` links to `https://glama.ai/mcp/servers/ebenezermoneyllc/ebenezer`, and populated discovery `keywords` and project URLs in `pyproject.toml`.

---

## v0.13.4 — CodeQL Linear-Time Regex, RegExp Escaping & Path-Containment Hardening

* **Linear-Time Category & Transfer-Payee Matching (`ebenezer/db/categories_and_payees.py`)**: I replaced the quadratic-backtracking `prop.*tax` check and whitespace-ambiguous transfer-payee patterns with linear-time `O(n)` substring bounds and collapsed-space regexes so pathological long strings cannot trigger polynomial backtracking (`py/polynomial-redos`).
* **Full RegExp Metacharacter Escaping & Normalized Path-Containment Guards (`ebenezer/static/js/eb_core.js`, `ebenezer/datafile_manager.py`, `ebenezer/guides_loader.py`, `tests/*`)**: I escaped all RegExp metacharacters when humanizing dotted validation field labels, expressed datafile and guide directory-containment guards via `os.path.normpath` + `.startswith(... + os.sep)` barriers recognized by CodeQL, and tightened `<script>` closing-tag and parsed-URL hostname assertions in the test suite.

---

## v0.13.3 — Incremental SimpleFIN Watermark Sync, Holdings Reconciliation & Refresh Guidance

* **Incremental `start-date` Watermark Lookback & Protocol v1/v2 Upstream Notices (`ebenezer/simplefin_sync.py`)**: I added automatic SimpleFIN `start-date` resolution (`SIMPLEFIN_MAX_LOOKBACK_DAYS = 43` on account preview and initial pulls to stay cleanly inside SimpleFIN Bridge's recommended 45-day window across all time zones, stepping forward to `last_download_end - 14` days of settlement overlap or `last_reconciled_date` on post-migration accounts while preserving explicit `start_date` overrides), added Protocol v2 `connections` institution-name mapping, and surfaced credential-scrubbed `warnings` from upstream `errors` and `errlist` notices across `preview-simplefin` and `import-simplefin`.
* **Holdings-Aware Statement Cash & Position Watermarks (`ebenezer/simplefin_sync.py`)**: When a SimpleFIN account includes `holdings`, I separate implied statement cash (`balance - Σ holdings.market_value`) for `last_download_ledger_bal` and record share quantities into `last_download_positions` on investment accounts for 1-click Reconcile while leaving bank, card, loan, and cash-only feeds unchanged.
* **Connection Status & Top-Bar Refresh Guidance (`ebenezer/templates/index.html`, `ebenezer/static/js/{eb_core,tab_settings}.js`, `ebenezer/static/js/accounts/import_dialogs.js`, [`docs/DEPLOYMENT_OPERATIONS.md`](docs/DEPLOYMENT_OPERATIONS.md))**: I added live connection-state readouts (`Not connected`, `Token saved`, and `Connected (N mapped accounts)`) in **Settings** and the top-bar **Data status** popover, surfaced SimpleFIN sync counts and upstream notices in refresh and pull toasts, and documented the one-time Setup Token and incremental daily/manual refresh workflow.

---

## v0.13.2 — Explicit `--fred-api-key` Guide Chart Downloads & Inline MCP Tool Annotation Literals

* **Explicit FRED API Key Configuration & `httpx` Log Credential Redaction (`ebenezer/finance/historical_data.py`, `ebenezer/logging_setup.py`, `ebenezer/simplefin_sync.py`, `scripts/guides/_chart_helpers.py`)**: I removed the unauthenticated `fredgraph.csv` scrape endpoint and implicit `FRED_API_KEY` environment-variable lookup from `load_fred_public_data()`, routing online FRED observations downloads strictly through `https://api.stlouisfed.org/fred/series/observations` via an explicit `set_fred_api_key()` / `fred_api_key=` parameter and shared `--fred-api-key` CLI flag across `scripts/guides/*/generate_charts.py` (with `httpx.URL` log-argument credential redaction across `httpx` and `httpcore` loggers plus HTTP/non-JSON error redaction, while runtime app Treasury yields remain zero-key via Yahoo Finance `^IRX` and bundled pre-2000 `TB3MS`).
* **Inline MCP Tool Safety Annotation Literals (`ebenezer/mcp/{schemas,tools_read,tools_simulate_and_clone,tools_import_assist}.py`)**: I replaced helper-constructed MCP tool `annotations` calls with explicit inline dictionary literals (`title`, `readOnlyHint`, `destructiveHint`, `idempotentHint`, and `openWorldHint`) across all 15 MCP tool definitions and removed the unused `build_mcp_tool_annotations` helper so static MCP directory AST scanners resolve safety hints directly.

---

## v0.13.1 — W3C `TDMRep` AI-Training Reservation (`NOTICE`, `.well-known/tdmrep.json` & `/terms/`)

* **Repository & Static-Site Text and Data Mining (`TDMRep`) Reservation ([`NOTICE`](NOTICE), [`.well-known/tdmrep.json`](.well-known/tdmrep.json), `ebenezer/data/legal/terms.md`, `scripts/static_site_pages.py`, `scripts/build_static_demo.py`, [`README.md`](README.md))**: I added a root `NOTICE` file, repository `.well-known/tdmrep.json` (`tdm-reservation: 1`), canonical `/terms/#4-text-and-data-mining-tdm-ai-training-reservation` policy clause, and static-site W3C `TDMRep` declarations (`/.well-known/tdmrep.json` ordered narrowest-first `/guides/*` -> `1` before `/` -> `0`, `/guides/*` `TDM-Reservation: 1` + `TDM-Policy` HTTP headers in `_headers`, and `<meta name="tdm-reservation" content="1">` on guide HTML pages) reserving third-party dataset harvesting and commercial AI training rights under EU Directive 2019/790 Art. 4(3) while leaving [`LICENSE`](LICENSE) verbatim `FSL-1.1-ALv2` and affirming local `.agents/AGENTS.md` AI coding assistant and read-only `--mcp` usage as Permitted Purposes.

---

## v0.13.0 — Social Security Claiming Age Optimization Sweep (`62–70`), SSE Heatmap & Resumable Checkpoints

* **Full Bellman DP Social Security Claiming Age Sweep (`ebenezer/finance/ss_claiming_sweep.py`, `ebenezer/finance/lifecycle_orchestrator.py`, `ebenezer/finance/decumulation.py`)**: I added a two-person (`9 × 9` ages `62–70`) and single-filer (`1 × 9` ages `62–70`) Social Security claiming age optimizer that evaluates every eligible claiming pair through the unmodified two-person Bellman backward induction and cent-exact Stage-2 playback engine across all three goals (`heirs`, `self`, and `roth_bequest`), scoring every cell and crossover age on `Lifetime Retirement Spending + Ending Value` (reconciling directly with `Cumulative Retirement Spending` on the Comparative Scorecard across fixed-spending, variable-guardrail, and early-depletion paths) while modeling SSA §202 `50%` spousal top-ups, survivor step-ups, OBBBA 2026 brackets and `$6,000` Senior Bonus phaseouts, Roth conversion runways, ACA §36B healthcare subsidies, 2-year Medicare IRMAA lookbacks, and SECURE 2.0 RMDs in both Today's `$` and Future Nominal `$`.
* **Center-Outward SSE Streaming, Multi-Core Worker Pool & `< 150 ms` Cooperative Cancellation (`ebenezer/api_ss_sweep.py`, `ebenezer/main.py`, `ebenezer/models.py`, `ebenezer/static/js/projections/*`)**: I wired `POST /api/projections/ss-sweep/stream` to stream cells center-outward (`anchor` -> Ring-1 neighbors -> bounding-box corner scouts -> Chebyshev rings `2..8`) from an isolated `spawn` worker pool that opens zero SQLite connections in worker processes and aborts in `< 150 ms` on `POST /api/projections/ss-sweep/cancel` or browser disconnect.
* **SQLite `0.13.0` Persistence, Resumable Partial Drafts & `"Data as of YYYY-MM-DD"` Staleness Tracking (`ebenezer/db/connection.py`, `ebenezer/db/ss_sweep_repository.py`, `ebenezer/snapshot_sync.py`)**: I added forward SQLite migration `0.13.0` (`ss_claiming_sweeps`, with automatic `.bak.<version>` pre-migration snapshots while keeping `ebenezer_backup_v1` archives unchanged at revision `1`), persisting `complete` sweeps alongside resumable `partial` checkpoints per optimization goal and computing a `< 0.2 ms` plain-English `staleness_diff` (`current`, `minor_drift`, or `assumptions_changed`) whenever plan settings, planned big purchases, tax years, or account balances shift.
* **Read-Only MCP Sweep Summary & Precomputed Static Showcase (`ebenezer/mcp/tools_read.py`, `docs/MCP_SERVER_SPEC.md`, `scripts/build_static_demo.py`, `scripts/static_site_pages.py`, `README.md`)**: I attached a compact `saved_ss_sweep` summary (`domain`, `staleness_diff`, `anchor_cell`, `best_cell_real`, and top 5 `top_cells`) to `get_household_summary(include_projections=True)` inside the `< 32 KB` stdio MCP budget while keeping the exact `15`-tool schema intact, and precomputed instant claiming-age heatmaps across the static web demo.

---

## v0.12.6 — Top-Level `README.md` Heading Hierarchy for MCP Server & Diagnostic Logs

* **`README.md` Outline Hierarchy ([`README.md`](README.md))**: Promotes `## Local AI Assistant & Read-Only MCP Server (Retirement Tax Planning, FIRE & Personal Finance)` (with a section divider after `## Upgrading`) and `## Diagnostic Logs & Troubleshooting` from `###` to top-level `##` headings so GitHub's table of contents and external MCP directory parsers do not nest them under `## Upgrading`.

---

## v0.12.5 — MCP Registry, Package & README Search Discovery Metadata (`FIRE`, `SWR` & Retirement Tax Planning)

* **MCP & Package Search Discovery Metadata ([`README.md`](README.md), [`pyproject.toml`](pyproject.toml), [`server.json`](server.json), `tests/test_desktop_packaging_and_container_release.py`)**: Spells out `Financial Independence (FIRE)`, `Safe Withdrawal Rate (SWR)`, `retirement tax planning`, and `tax calculator` across `README.md`, `pyproject.toml`, and `server.json` (`title` and `description` bounded within the `<= 100`-character MCP Registry schema) while preserving the non-prescriptive, non-advisory vocabulary boundary.

---

## v0.12.4 — Authenticated Remote Restart Server, MCP TDQS Tier-A Schemas, GHCR `:latest` MCP Snippets & Inline Fair Source Links

* **Authenticated Remote `Restart Server` Over Tailscale & LAN (`ebenezer/server_control.py`, `ebenezer/static/js/eb_settings_network.js`, `tests/test_server_control.py`)**: Allows passcode-authenticated Tailscale and LAN sessions to trigger `POST /api/server/restart` on desktop/home-server (`python -m ebenezer`) installs (with a remote disconnect confirmation warning when `bind_mode` is set to `127.0.0.1`), while keeping `POST /api/server/stop`, diagnostic logs, and MCP host-path snippets strictly loopback-only (`127.0.0.1`).
* **MCP Tool Annotations, 100% Parameter Descriptions & Sibling Disambiguation (`ebenezer/mcp/{schemas,tools_read,tools_simulate_and_clone,tools_import_assist}.py`, `tests/test_mcp_server.py`)**: Adds meaningful `title` fields, standard MCP safety `annotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`), `100%` per-parameter `description` coverage (including canonical `bucket` enum values on `query_transactions`), and concise sibling-routing guidance across all 15 MCP tools while keeping the serialized `tools/list` JSON-RPC envelope well inside the `< 32 KB` budget.
* **Standalone Docker MCP `:latest` Tag Alignment (`ebenezer/server_control.py`, `ebenezer/static/js/settings/settings_mcp_connect.js`, `scripts/static_site_pages.py`)**: Aligns standalone `docker run -i --rm` MCP snippets with `ghcr.io/ebenezermoneyllc/ebenezer:latest` (matching `docker-compose.yml`) so untagged `0.12.x` patch bumps never emit nonexistent GHCR SemVer tags.
* **Inline `/fair-source/` Prose Links (`scripts/static_site_pages.py`, `README.md`, `tests/test_static_demo_build.py`)**: Links prose mentions of `"Fair Source"` on the homepage hero and license FAQ (`/`), comparison matrix (`/compare/`), all 27 financial guide footers (`/guides/<slug>/`), and `README.md` directly to `/fair-source/` without expanding the 14-link global footer.

---

## v0.12.3 — Standalone `/fair-source/` Announcement Page (`FSL-1.1-ALv2`)

* **Standalone Fair Source Announcement Page (`scripts/static_site_pages.py`, `scripts/build_static_demo.py`, `tests/test_static_demo_build.py`)**: Publishes `/fair-source/` explaining why Ebenezer Money LLC releases its local Python and SQLite personal finance register, portfolio backtester, and U.S. retirement tax simulator under verbatim Fair Source `FSL-1.1-ALv2` (converting each release automatically to Apache 2.0 after two years), wired into `/architecture/`, `/terms/`, `sitemap.xml`, and `llms.txt`.

---

## v0.12.2 — Glama MCP Tool-Catalog Link & Schema Release Runbook

* **Glama MCP Listing Reference & Release Runbook ([`README.md`](README.md), [`docs/DEPLOYMENT_OPERATIONS.md`](docs/DEPLOYMENT_OPERATIONS.md))**: Links the live [Glama MCP server catalog (`ebenezermoneyllc/ebenezer`)](https://glama.ai/mcp/servers/ebenezermoneyllc/ebenezer) in `README.md` so readers can inspect the 15 tool schemas online before installing, and documents in `docs/DEPLOYMENT_OPERATIONS.md` that Glama's hosted container release only needs a manual rebuild when `ebenezer/mcp/*` tool, resource, or prompt schemas change.

---

## v0.12.1 — Glama MCP Directory Maintainer Ownership Manifest

* **Glama MCP Organization Ownership Manifest ([`glama.json`](glama.json))**: Adds root [`glama.json`](glama.json) conforming to `https://glama.ai/mcp/schemas/server.json` (`maintainers: ["paulfdunn"]`) so the `ebenezermoneyllc/ebenezer` GitHub Organization repository can be verified and claimed on the Glama MCP directory.

---

## v0.12.0 — Read-Only Local MCP Server, Privacy Filter, Settings 1-Click Connect & AI Discovery

* **Acyclic Stdio MCP Server & Stateless What-If Engine (`ebenezer/mcp/*`, `ebenezer/snapshot_sync.py`, `ebenezer/desktop.py`)**: Adds `python -m ebenezer --mcp` exposing `15` tools (including `preview_account_reconcile`, Zero-PII `diagnose_statement_file` with `.xls`/`.pdf`/`.xlsx` magic-byte checks, dry-run `validate_import_file`, `datafile_slug` switching across read/report/clone tools, `hypothetical_sleeves`/`portfolio_id`/`include_recent_trades` on `analyze_portfolios_and_wash_sales`, and stateless multi-event `evaluate_extended_what_if_scenario`), `31` resources, and `7` prompts over `stdio` JSON-RPC 2.0 (auto-accepting newline-delimited or `Content-Length:` `stdin` framing, emitting strictly newline-delimited JSON under a `< 32 KB` response budget).
* **SQLite Read-Only Enforcement & `--mcp-redact-details` Privacy Filter (`ebenezer/db/connection.py`, `ebenezer/mcp/schemas.py`)**: Enforces `PRAGMA query_only=ON` on existing SQLite datafiles (allowing writes strictly on newly minted clone targets in `create_scenario_datafile` or empty-dir startup), skips intraday warmup threads and `ebenezer.lock`, blocks `<data_dir>` and dot-directories in file diagnostics, exposes zero delete tools or `secrets.json` access, and adds `--mcp-redact-details` to mask `person_1_name`/`person_2_name`, `capex_items.notes`, `payee_rules`, `gdrive_sync_path`, host `db_path`, `payee`, `memo`, `external_id`, and `4+`-digit account numbers to `"••••"` with `$0.01` numeric parity.
* **Loopback Settings 1-Click MCP Config Generator (`ebenezer/server_control.py`, `ebenezer/templates/index.html`, `ebenezer/static/js/settings/settings_mcp_connect.js`)**: Adds a loopback-only **Connect AI Assistant (Local Read-Only MCP)** generator inside Settings supporting Claude Desktop, Claude Code CLI, Cursor/Windsurf, and Generic MCP JSON across `.venv`, `docker exec -i`, and standalone `docker run -i --rm -v ebenezer_data:/data` modes with `--mcp-redact-details` enabled by default.
* **Container Metadata, MCP Registry & AI Discovery ([`server.json`](server.json), [`Dockerfile`](Dockerfile), [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml), [`docs/MCP_SERVER_SPEC.md`](docs/MCP_SERVER_SPEC.md), `scripts/static_site_pages.py`)**: Adds OCI `io.modelcontextprotocol.server.name` labels/annotations and `COPY docs ./docs`, `server.json` (`2025-12-11/server.schema.json`), container MCP CI smoke verification, tagged-release `mcp-publisher` OIDC publishing, root `CLAUDE.md`/`AGENTS.md`, and `/self-hosted/#local-mcp-server`, `/architecture/#fork-vs-vibe-code`, `llms.txt`, and `SoftwareApplication` JSON-LD updates.

---

## v0.11.1 — Standalone `compose.yaml` Download Snippet & GHCR `main`-Push Sync Guardrails

* **Zero-Clone `compose.yaml` Download Snippet ([`README.md`](README.md))**: Adds the direct `curl -fsSL https://raw.githubusercontent.com/ebenezermoneyllc/ebenezer/main/docker-compose.yml -o compose.yaml` and `docker compose ps` commands to **Option C: Docker Compose** so terminal users can start the pre-built GHCR image from any empty folder without cloning the repository.
* **GHCR `main`-Push Sync & CI Watch Runbooks ([`docs/DEPLOYMENT_OPERATIONS.md`](docs/DEPLOYMENT_OPERATIONS.md), `.agents/skills/{git_workflow,operational_manual}/SKILL.md`)**: Documents automatic multi-arch GHCR `:latest` publishing via `.github/workflows/docker-publish.yml` on `main` pushes and `vX.Y.Z` tags, forbids manual single-arch local `docker push` overwrites, and requires `gh run watch --exit-status` verification whenever pushing to `main` or tagging a release.

---

## v0.11.0 — Multi-Arch GHCR Container Image, Named Volume Compose & CLI Passcode Helper

* **Multi-Architecture GHCR Container Publishing & OCI Image Metadata ([`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml), [`Dockerfile`](Dockerfile))**: Publishes pre-built `linux/amd64` and native `linux/arm64` images to `ghcr.io/ebenezermoneyllc/ebenezer` (`:latest` and `:sha-<7char>` on runtime `main` pushes, plus `:0.11.0` and `:0.11` on SemVer release tags) gated by a live container `HEALTHCHECK`, `--print-passcode`, and `POST /api/auth/unlock` smoke test, and adds standard OpenContainers (`org.opencontainers.image.*`) labels to Stage 2 of [`Dockerfile`](Dockerfile).
* **Standalone Copy-Paste `docker-compose.yml` & Portable Named Volume ([`docker-compose.yml`](docker-compose.yml), [`README.md`](README.md), [`docs/DEPLOYMENT_OPERATIONS.md`](docs/DEPLOYMENT_OPERATIONS.md), [`scripts/static_site_pages.py`](scripts/static_site_pages.py))**: Switches [`docker-compose.yml`](docker-compose.yml) to pull `ghcr.io/ebenezermoneyllc/ebenezer:latest` with a named `ebenezer_data:/data` volume (preventing non-root `UID 1000` host bind-mount permission errors on Linux, Portainer, Dockge, and NAS hosts) and documents `HOST=0.0.0.0` / `HOST=<tailscale-ipv4>` bindings alongside commented `build: .` instructions for local source builds.
* **`python -m ebenezer --print-passcode` CLI Helper & Unlock Guidance ([`ebenezer/desktop.py`](ebenezer/desktop.py), [`ebenezer/network_access.py`](ebenezer/network_access.py), [`ebenezer/main.py`](ebenezer/main.py))**: Adds `--print-passcode` to print (and initialize if absent) the local/Docker network access passcode from `<data_dir>/secrets.json` without acquiring `ebenezer.lock` or writing secrets to logs, updating startup and browser unlock guidance to `docker exec ebenezer python -m ebenezer --print-passcode`.
* **Upgrading Existing `0.10.x` Docker Bind-Mount Setups (`~/.ebenezer:/data`)**: Existing `0.10.x` Docker users whose SQLite datafiles live in a `~/.ebenezer:/data` host bind mount can either keep `volumes: - ~/.ebenezer:/data` in their local compose file or export an `ebenezer_backup_v1` JSON backup before switching to the `ebenezer_data` named volume and import it via **Settings → Data Files, Backups & Program Migration**.

---

## v0.10.11 — Verification-First GitHub README & Unified Screenshot Showcase

* **GitHub `README.md` Verification Proof & Unified 3-Screenshot Showcase ([`README.md`](README.md))**: Surfaces the `2,400+` automated test suite and `95%+` tax/Bellman DP coverage in the top repository summary, reunites all three clickable product screenshots (`Projections`, `Portfolio Backtester`, `Accounts & Register`) above `What It Covers`, clarifies optional Tailscale/home Wi-Fi remote access, and aligns the verification and `.agents/` customization section with `/about/`.

---

## v0.10.10 — Unified Front-Door Screenshot Gallery & Tailscale Remote-Access Copy

* **Unified 3-Screenshot Homepage Gallery ([`scripts/static_site_pages.py`](scripts/static_site_pages.py), [`ebenezer/static/css/styles.css`](ebenezer/static/css/styles.css))**: Moves the primary `Projections` screenshot out of the `#hero` text card into `#app-previews` above the 2-column `Portfolios` and `Accounts` previews so `#hero` stays a compact text-and-CTA front door and all three screenshots align to the full column width directly above `#stats-strip` without double borders.
* **Accurate Tailscale Remote-Access Phrasing ([`scripts/static_site_pages.py`](scripts/static_site_pages.py))**: Clarifies across `/`, `/compare/`, `/self-hosted/`, `/architecture/`, and `llms.txt` that Ebenezer Money runs locally on `macOS`, `Windows`, `Linux`, or `Docker` with optional remote access over Tailscale or home Wi-Fi.

---

## v0.10.9 — Static Site Consolidation, Edge Redirects & Front-Door Hierarchy

* **Static Site Consolidation & Cloudflare Pages `301` Redirects ([`scripts/static_site_pages.py`](scripts/static_site_pages.py), [`scripts/build_static_demo.py`](scripts/build_static_demo.py))**: Folds Fair Source `FSL-1.1-ALv2` and AI customization details from `/source-available/` into `/architecture/`, folds concise dealbreaker Q&As from `/faq/` into `/` (`Quick Answers`), emits Cloudflare Pages `301` `_redirects` rules for retired `/source-available/` and `/faq/` URLs, and slims sticky navigation to 7 single-row primary links across static pages and `/demo/`.
* **Reunited 3-Screenshot Homepage Showcase & Typographic Hierarchy ([`ebenezer/static/css/styles.css`](ebenezer/static/css/styles.css), [`ebenezer/templates/index.html`](ebenezer/templates/index.html))**: Reunites the three homepage product screenshots directly above the four verified codebase proof cards, removes duplicate homepage overview cards, widens the sticky header container for single-row desktop navigation, scales front-door hero typography with `text-wrap: balance`, and formats mobile proof cards as a compact `2×2` grid.

---

## v0.10.8 — Verification-First Static Showcase & About Page Proof

* **Verification-First Homepage Hero, Elevated Proof Cards & SERP Descriptions ([`scripts/static_site_pages.py`](scripts/static_site_pages.py), [`scripts/build_static_demo.py`](scripts/build_static_demo.py))**: Leads the homepage hero overview with the live automated test count and `95%+` Roth conversion and tax engine coverage, elevates the four verified codebase proof cards directly beneath the hero card above secondary screenshots, and highlights `2,400+` automated tests and `95%+` tax test coverage across `/`, `/source-available/`, and `/retirement-tax-planner/` meta descriptions while keeping `<title>` and `<h1>` search clusters unchanged.
* **Concrete Verification & Testing Standards on About ([`ebenezer/data/legal/about.md`](ebenezer/data/legal/about.md))**: Replaces generic `pytest` copy with explicit verification proof matching [`README.md`](README.md) (`2,400+` automated tests, more lines of test code than application code, `90%+` overall and `95%+` tax/Bellman DP code test coverage, cent-exact split and paired-transfer conservation, IRS and 50-state bracket oracles, fuzz testing, and headless Chrome GUI suites).
* **`PATCH`-Only Version-Bump Fast Path in Affected-Test Selector ([`scripts/run_affected_tests.py`](scripts/run_affected_tests.py))**: Isolates pure `PATCH` SemVer edits in [`ebenezer/__init__.py`](ebenezer/__init__.py) to SemVer, packaging, sample, static-bundle, and doc-sync contract suites rather than invalidating every [`ebenezer/config.py`](ebenezer/config.py) consumer across local runs and pull-request CI, while preserving full reverse-dependency propagation on `MAJOR`/`MINOR` bumps or non-version edits.

---

## v0.10.7 — Concise Third-Party Trademark & Non-Affiliation Notice

* **Uniform Third-Party Trademark & Non-Affiliation Notice**: Adds a concise, brand-agnostic third-party trademark and non-affiliation notice across [`ebenezer/data/legal/disclaimer.md`](ebenezer/data/legal/disclaimer.md), [`ebenezer/data/guides/why-spreadsheets-fail-at-roth-conversions/guide.md`](ebenezer/data/guides/why-spreadsheets-fail-at-roth-conversions/guide.md), and `/compare/`.

---

## v0.10.6 — Progressive Heir Tax Modeling, Roth Conversion Guide Audit & CI Gates

* **Progressive 10-Year Heir Tax, IRC §1014 Step-Up Preservation & 3-Mode Terminal Goals (`ebenezer/finance/*`)**: Models 10 equal annual SECURE 2.0 inherited Traditional IRA distributions across progressive federal brackets above the heir's baseline taxable income (with IRC §691(c) federal estate-tax deduction relief), preserves appreciated post-60 Taxable holdings for IRC §1014 death basis step-up under the `"heirs"` objective (harvesting `0%`-bracket LTCG headroom without breaching ACA `400%` FPL or NIIT thresholds), and aligns terminal valuation across `"heirs"`, `"self"` (**Ending Spendable Value (During Your Lifetime)**), and `"roth_bequest"`.
* **Tax Engine & Golden Scenario Refinements**: Updates retirement tax projection scenarios, golden fixtures, and shared chart formatting helpers following statutory tax-engine refinements.
* **Restructured Multi-Year Roth Conversion vs. DIY Spreadsheet Guide & `/compare/` Coverage**: Updates [`ebenezer/data/guides/why-spreadsheets-fail-at-roth-conversions/`](ebenezer/data/guides/why-spreadsheets-fail-at-roth-conversions/guide.md) and [`scripts/guides/why-spreadsheets-fail-at-roth-conversions/generate_charts.py`](scripts/guides/why-spreadsheets-fail-at-roth-conversions/generate_charts.py) to apply age-65+ federal standard deduction add-ons on uniform bracket fills, trim the pre-65 ACA `400%` FPL reference line to pre-Medicare ages `60–64`, decompose 5%-compounded lifetime tax and healthcare drag, benchmark a 2-phase manual spreadsheet rule alongside single-ceiling and Bogleheads Retiree Portfolio Model (`RPM v26.2`) workflows, and add a DIY retirement spreadsheet comparison section on `/compare/`.
* **GitHub Actions PR-Affected & Sharded Release Suites + Publisher Schema**: Adds pull-request affected backend/GUI gates and sharded full-release suites (`.github/workflows/ci.yml`, excluding `@pytest.mark.gui` headless Chrome runs from fast `core-ci`) and includes the public GitHub organization URL in static-site `Organization` JSON-LD `sameAs` metadata.

---

## v0.10.0 — Initial Public Beta (FSL-1.1-ALv2)

Initial public Fair Source release (`FSL-1.1-ALv2`, converting to Apache 2.0 on the second anniversary of release) modeling U.S. federal and 50-state (+ D.C.) tax schedules in `USD`.

### Unified Local SQLite Household Ledger & Read-Only Imports

* **Single-Register Multi-Account SQLite WAL Ledger (`ebenezer/db/*`)**: Tracks checking, savings, cash, taxable brokerage, Traditional IRA/401(k), Roth IRA/401(k), HSA, credit card, loan/mortgage, and home/other asset accounts locally in `<data_dir>/files/*.db` with multi-leg split transactions (`transaction_splits`), paired inter-account transfers, chronological Average Cost basis, Day-0 opening setup, Statement-as-Truth reconciliation, and Big Purchases sinking-fund reserves (`capex_items`).
* **Read-Only Statement Importers & Open Exit Paths**: Supports read-only imports from bank and brokerage `CSV`/`TSV` profiles (`Fidelity`, `Charles Schwab`, `Vanguard`, `Citi`, `Bank of America`, and generic CSV), `OFX`/`QFX` statements (including `<INVTRANLIST>` and `<INVPOS>`), `Quicken` Mac/Windows exports, `Moneydance` JSON archives, optional `SimpleFIN Bridge` feeds, and lossless 4-mode `ebenezer_backup_v1` JSON archives (`docs/BACKUP_JSON_SPEC.md`) plus itemized UTF-8 CSV exports.

### Portfolio Tracking, Empirical Backtesting & Built-In Reports

* **Multi-Portfolio Tracking & Next-Day Open (`t + 1`) Trend Backtesting (`ebenezer/finance/*`)**: Tracks named portfolios with actual Time-Weighted Return (`TWR`), Money-Weighted Return (`XIRR`), 30-day IRC §1091 cross-account wash-sale indicators, ex-dividend adjustment-lag warnings, **Market & Holdings Today**, and empirical backtests comparing Buy & Hold allocations against `50/200-Day Moving Average` (`MA`), `Single Moving Average` (`SMA`), and `Multi-Moving Average` (`MMA`) trend rules over common historical date windows.
* **5 Built-In Declarative Accounting & Tax Reports (`ebenezer/reports/`)**: Ships **Spending & Income by Category**, **Cash Flow by Period**, **Payee Summary**, **Tax Deductions & Contributions** (Schedule A, Form 8889 HSA, Form 8606 non-deductible IRA basis, Schedule C/E, and retirement contributions/distributions backed by SQLite `category_rules` and `v_cashflow_entries`), and **Capital Gains & Realized Cost Basis** (`FIFO`, Specific-ID `LIFO` simulation, and `Average Cost` with explicit missing-basis flags and CSV export).

### 5-Stage Lifecycle & 2026 U.S. Retirement Tax Simulator

* **2026 Federal & 50-State Tax Engine**: Models 2026 OBBBA federal brackets across all four IRS filing statuses (`Single`, `MFJ`, `HOH`, `MFS`), pure-register Schedule A itemization with the `$40,000` SALT cap (`P.L. 119-21 §70120`) and `$750,000` IRC §163(h)(3) mortgage proration, additive age-65+ `$6,000` Senior Bonus phaseouts, 50-state + D.C. progressive brackets and planned retirement state relocation (`state_tax_tables.py`), Constant-Risk Household Tax Location (`asset_location.py`), empirical Taxable stock qualified dividends, LTCG stacking, `3.8%` NIIT, Social Security IRC §86 taxation, pre-65 ACA §36B `138%–400%` FPL cliffs, two-year Medicare Part B/D IRMAA lookbacks, pre-age-60 5-year Roth conversion ladders (`IRC §408A(d)(3)(F)`), HSA medical-first offsets (`IRC §223(f)`), Rule 72(t) SEPP, SECURE 2.0 RMDs (IRS Table III & Joint Life Table II), 10-year Inherited IRAs, and `40%` IRC §2001/§691(c) federal estate tax.
* **Two-Stage Bellman Dynamic Programming & Closed-Loop Monte Carlo**: Solves multi-decade withdrawal and Roth conversion schedules backward from age 95 across `3D` and `4D` (+ Beneficiary IRA) reachable balance grids (`$1,000` Standard and `$250` High-Precision Stage-2 cliff refinement with cooperative cancellation) and replays policy surfaces closed-loop across 500 Monte Carlo paths (`stochastic_tax_engine.py`), paired with Sequence of Returns shock comparisons, `27` plain-English financial guides, `6` Stage 1–5 sample households, one-command native desktop launcher setup (`scripts/install_launcher.py --setup`), non-root Docker Compose, passcode-protected Tailscale/LAN access, and GitHub Actions CI.
