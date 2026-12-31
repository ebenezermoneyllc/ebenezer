# Repository Assistant Entrypoint — Ebenezer Money

Read [`.agents/AGENTS.md`](.agents/AGENTS.md) for all repository engineering rules, domain skills (`.agents/skills/*/SKILL.md`), SQLite concurrency rules, and verification gates.

## Local Read-Only MCP Server (`python -m ebenezer --mcp`)

* Launch over `stdio`: `.venv/bin/python -m ebenezer --mcp --mcp-redact-details` (or `docker exec -i ebenezer python -m ebenezer --mcp --mcp-redact-details`).
* Provides `21` tools, `31` resources, and `7` prompts with `PRAGMA query_only=ON` on user SQLite files (`created_via_mcp = 0`), writes scoped strictly to `created_via_mcp = 1` sandboxes/clones/demos, zero delete tools, zero `secrets.json` access, and `< 32 KB` JSON-RPC envelopes.
* Pass `--mcp-redact-details` when connecting cloud-hosted AI assistants so PII fields are masked while all `$0.01` financial totals remain exact.
* See [`docs/MCP_SERVER_SPEC.md`](docs/MCP_SERVER_SPEC.md), [`docs/DEPLOYMENT_OPERATIONS.md`](docs/DEPLOYMENT_OPERATIONS.md), and [`DESIGN.md`](DESIGN.md).
