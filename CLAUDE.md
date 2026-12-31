# Claude Code & Local MCP Guide — Ebenezer Money

Ebenezer Money is a local-first Python and SQLite personal finance register, portfolio backtester, and U.S. retirement tax simulator (`FSL-1.1-ALv2`).

## Local Read-Only MCP Server

* Launch over `stdio` JSON-RPC 2.0: `.venv/bin/python -m ebenezer --mcp --mcp-redact-details` (or `docker exec -i ebenezer python -m ebenezer --mcp --mcp-redact-details`).
* Exposes `21` tools, `31` resources, and `7` prompts (`PRAGMA query_only=ON` on user `created_via_mcp = 0` SQLite files, writes scoped strictly to `created_via_mcp = 1` sandboxes/clones/demos with automatic read-only lock-down on web imports, zero delete tools, zero `secrets.json` access, `< 32 KB` response budget).
* `--mcp-redact-details` masks `person_1_name` / `person_2_name`, payees, memos, `capex_items.notes`, `payee_rules`, `gdrive_sync_path`, host `db_path`, `external_id`, and `4+`-digit account numbers to `"••••"` while preserving `$0.01` numeric parity.
* Full MCP contract: [`docs/MCP_SERVER_SPEC.md`](docs/MCP_SERVER_SPEC.md) · Registry metadata: [`server.json`](server.json).

## Coding & Verification Rules for Repo Edits

* Read [`.agents/AGENTS.md`](.agents/AGENTS.md), [`DESIGN.md`](DESIGN.md), and `.agents/skills/*/SKILL.md` before modifying `ebenezer/`, `scripts/`, or `tests/`.
* Use `.venv/bin/python` for all Python and test commands (`scripts/run_affected_tests.py`, `--gui`, `--release`).
* All outputs remain educational and non-prescriptive (register facts and conditional scenario outputs only; never emit buy/sell orders or tax-filing directives).
