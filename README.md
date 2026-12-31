# Ebenezer Money

I built Ebenezer Money because I got tired of choosing between cloud finance subscriptions that store my records on someone else's server and retirement spreadsheets that break once you add real tax cliffs.

It is a free, local-first personal finance register, Financial Independence (`FIRE`) planner, portfolio backtester, and U.S. retirement tax planning & tax calculator simulator written in Python and SQLite. Everything runs privately on hardware you own (`macOS`, `Windows`, `Linux`, or Docker — with optional remote access over Tailscale or home Wi-Fi) under the [Fair Source](https://ebenezermoney.com/fair-source/) [`FSL-1.1-ALv2`](LICENSE) license (converting each release to Apache 2.0 after two years) with no subscriptions and no cloud accounts.

* **Release status & scope:** Public Beta (`v0.14.0`) · U.S. federal and 50-state (+ D.C.) tax rules in U.S. dollars (`USD`)
* **Verification:** `2,400+` automated tests — more lines of test code than app code, `90%+` overall and `95%+` tax & Bellman DP code test coverage
* **Website & live interactive demo (no signup, 6 sample households):** https://ebenezermoney.com/ · https://ebenezermoney.com/demo/
* **27 plain-English financial guides & architecture notes:** https://ebenezermoney.com/guides/ · https://ebenezermoney.com/architecture/

> **Educational Software Only:** Ebenezer Money is strictly local, read-only software for personal household organization and mathematical scenario simulation. Neither Ebenezer Money LLC nor this software provides financial, investment, legal, or tax advice, trade execution, or funds transfer. Always consult a qualified CPA, tax attorney, or fiduciary advisor before executing investment trades, Roth conversions, Rule 72(t) elections, Social Security claims, or tax filings.

[![Ebenezer Money Time-to-FI & Projections tab](scripts/static_assets/screenshots/projections-cone.png)](https://ebenezermoney.com/demo/#projections)

| [Portfolio Backtester](https://ebenezermoney.com/demo/#portfolios) | [Accounts & Register](https://ebenezermoney.com/demo/#accounts) |
| :--- | :--- |
| [![Portfolio Backtester](scripts/static_assets/screenshots/portfolios-backtest.png)](https://ebenezermoney.com/demo/#portfolios) | [![Accounts & Register](scripts/static_assets/screenshots/accounts-register.png)](https://ebenezermoney.com/demo/#accounts) |

---

## What It Covers

Your checking, savings, credit card, loan, HSA, taxable brokerage, Traditional IRA/401(k), and Roth accounts, multi-leg splits, reconciliation, Average Cost basis, and Big Purchases sinking funds live in plain local SQLite files (`files/*.db`) with strictly read-only imports (`CSV`/`TSV`, `OFX`/`QFX`, `Quicken`, `Moneydance`, and optional `SimpleFIN Bridge`).

From that same register, the app tracks actual Time-Weighted Return (`TWR`) and Personal Return (`XIRR`) across deposits and withdrawals, backtests Buy & Hold sleeves against Next-Day Open (`t + 1`) `MA` (50/200-Day Moving Average), `SMA` (Single Moving Average), and `MMA` (Multi-Moving Average) trend rules, and serves five built-in accounting and Capital Gains reports (`FIFO`, Specific-ID `LIFO` simulation, and `Average Cost`).

Because the retirement planner reads straight from your register, you never re-type account totals into a browser form. It runs Financial Independence (`FIRE`) / Time-to-FI Monte Carlo projection cones, Safe Withdrawal Rate (`SWR`) tables, and a Two-Stage Bellman dynamic programming Roth conversion solver covering OBBBA federal and 50-state brackets, the $6,000 Senior Bonus, Schedule A SALT caps, pre-65 ACA healthcare cliffs, two-year Medicare IRMAA lookbacks, SECURE 2.0 RMDs, Rule 72(t) SEPP schedules, and 10-year Inherited IRAs.

For Social Security timing, a Two-Person `9 × 9` Social Security Claiming Sweep (`Ages 62–70`) evaluates all `81` couple claiming-age pairs (or `9` single-filer ages) by re-solving backward Bellman dynamic programming Roth conversions at every pair instead of scoring benefits in isolation. It accounts for `100%` gross Social Security inclusion in pre-65 ACA `400%` FPL Modified Adjusted Gross Income, two-year Medicare IRMAA lookbacks, 50-state taxes, `50%` spousal top-ups (`0%` delayed credits past `67`), and compressed `Single` survivor brackets, streaming live center-outward progress with stop/resume SQLite checkpoints and `"Data as of YYYY-MM-DD"` plan-change tracking.

---

## Quick Start 1: Download ZIP (No Git or GitHub Account Needed)

This is the easiest path on `macOS`, `Windows`, or `Linux` if you do not use Git. You only need `Python 3.12+` (free from https://www.python.org/downloads/) — the official macOS and Windows installers install side-by-side without overwriting system files (open a new Terminal/PowerShell window afterward so your `PATH` updates; on Linux, install `python3.12` and `python3-venv` side-by-side via your package manager rather than replacing `/usr/bin/python3`).

1. **Download the ZIP**: On https://github.com/ebenezermoneyllc/ebenezer, click the green **`<> Code`** button and choose **Download ZIP** (or download the source `.zip` from the latest **Releases** page).
2. **Move it to a permanent folder**: Unzip the file and move the extracted folder (`ebenezer-main` or `ebenezer`) out of `Downloads` into a permanent spot — for example, `~/ebenezer` on macOS/Linux or `C:\Users\<YourName>\ebenezer` on Windows — because your desktop app icon points to this folder.
3. **Run the one-time setup command**: Open **Terminal** (macOS/Linux) or **PowerShell** (Windows) inside that folder and run:

   **macOS / Linux:**

   ```bash
   cd ~/ebenezer   # or the permanent folder you chose
   python3 --version   # Must be 3.12+ (macOS's built-in /usr/bin/python3 is 3.9; use python3.12 or python3.13 if needed)
   python3 scripts/install_launcher.py --setup
   ```

   **Windows PowerShell:**

   ```powershell
   cd C:\Users\<YourName>\ebenezer   # or the permanent folder you chose
   py -3 --version   # Must be 3.12+
   py -3 scripts\install_launcher.py --setup
   ```

4. **Launch from your desktop icon**: `--setup` creates an isolated `.venv`, installs pinned packages from `requirements.lock`, and builds a native local app icon (`/Applications/Ebenezer Money.app` on macOS, Start Menu shortcut on Windows, or Applications menu entry on Linux), with optional prompts for a Desktop shortcut and quiet start at login. Because the icon is built locally on your computer, it triggers no macOS Gatekeeper or Windows SmartScreen warnings and needs no open terminal window day-to-day.

To restart or shut down later, open **Settings → External Data Sources & Update Schedule → Network Access & Passcode** and click **Restart Server** or **Stop Server**. To remove the desktop icon without touching your SQLite household files, run `.venv/bin/python scripts/install_launcher.py --uninstall`.

---

## Quick Start 2: Git Clone & Docker (Developers & Home Servers)

Cloning with Git enables one-command `git pull` upgrades and full access to Docker Compose and the test suite:

```bash
git clone https://github.com/ebenezermoneyllc/ebenezer.git
cd ebenezer
```

### Option A: One-Command Desktop App Icon (Python 3.12+)

```bash
# macOS / Linux (supports --desktop, --start-at-login, and --non-interactive)
python3 scripts/install_launcher.py --setup

# Windows PowerShell
py -3 scripts\install_launcher.py --setup
```

### Option B: Manual Command-Line Launch (Python 3.12+ `.venv`)

**macOS / Linux:**

```bash
python3 --version   # Must be 3.12+
python3 -m venv .venv
.venv/bin/pip install --no-deps -r requirements.lock
.venv/bin/python -m ebenezer
```

**Windows PowerShell:**

```powershell
py -3 --version     # Must be 3.12+
py -3 -m venv .venv
.venv\Scripts\pip install --no-deps -r requirements.lock
.venv\Scripts\python -m ebenezer
```

`python -m ebenezer` binds strictly to `127.0.0.1:8080` by default (automatically picking a free local port if `8080` is busy) and opens your browser. Pass `--no-browser` for headless launches or `--port <port>` to choose a port. Your SQLite datafiles live in your OS application-data folder (`~/Library/Application Support/Ebenezer Money/files/*.db` on macOS, `%LOCALAPPDATA%\Ebenezer Money\files\*.db` on Windows, or `~/.ebenezer/files/*.db` on Linux) and are never stored inside the code folder.

### Option C: Docker Compose (Home Server, NAS, Portainer, Linux, macOS, Windows)

Pre-built multi-architecture (`linux/amd64` and `linux/arm64`) images publish to `ghcr.io/ebenezermoneyllc/ebenezer:latest` (plus `:0.14.0` and `:0.14`), so you can start from a cloned repository or paste [`docker-compose.yml`](docker-compose.yml) straight into Portainer, Dockge, Unraid, Synology, or any empty folder (`compose.yaml`) without running `git clone`:

```bash
# If you have not cloned the repo, download compose.yaml into any empty folder first:
curl -fsSL https://raw.githubusercontent.com/ebenezermoneyllc/ebenezer/main/docker-compose.yml -o compose.yaml

# Pull the pre-built GHCR image and start in the background
docker compose up -d

# Print the initial browser access passcode (stored at 0600 inside ebenezer_data:/data/secrets.json)
docker exec ebenezer python -m ebenezer --print-passcode

# Inspect health & logs, or stop cleanly (preserves your ebenezer_data SQLite volume)
docker compose ps
docker compose logs -f
docker compose down
```

`docker-compose.yml` binds `127.0.0.1:8080` on the host by default and persists `/data` in a portable named volume (`ebenezer_data:/data`) owned by non-root user `ebenezer` (`UID 1000`, `0700` permissions). On a headless home server, NAS, or Tailscale node, expose the port on your network or Tailscale IPv4 (`HOST=0.0.0.0 docker compose up -d` or `HOST=100.64.0.12 docker compose up -d`, or edit `ports:` in Portainer/Dockge); if port `8080` is busy, pass `PORT=8081 docker compose up -d`. Because Docker bridge traffic arrives from a virtual IP, opening `http://127.0.0.1:8080` prompts for the passcode printed by `--print-passcode` above. To compile local Python or JavaScript edits instead of pulling GHCR, uncomment `build: .` in `docker-compose.yml` and run `docker compose up -d --build` (or `docker build -t ebenezer:local .`).

---

## Upgrading

Your SQLite household files (`files/*.db`) live in your OS application-data folder outside the code folder, so replacing or updating the code folder never touches your financial data.

**If you downloaded the ZIP (no Git):**

1. Download the latest ZIP from GitHub (`<> Code → Download ZIP` or **Releases**) and unzip it to replace your existing `ebenezer` folder (or into a new permanent folder).
2. Open Terminal / PowerShell in that folder and re-run `python3 scripts/install_launcher.py --setup` (`py -3 scripts\install_launcher.py --setup` on Windows) to refresh `.venv` and update the desktop app icon.

**If you run the pre-built GHCR Docker image:**

```bash
docker compose pull && docker compose up -d
```

**If you cloned with Git:**

```bash
git pull
.venv/bin/pip install --no-deps -r requirements.lock   # or, for local Docker builds: docker compose up -d --build
```

Whenever a future release updates the SQLite schema, `init_database()` automatically creates an atomic `<datafile>.db.bak.<prior_version>` backup in your data folder before applying migrations. Click **Watch → Custom → Releases** on GitHub if you want notifications when new releases land.

---

## Local AI Assistant & Read-Only MCP Server (Retirement Tax Planning, FIRE & Personal Finance)

Connect **Claude Desktop**, **Claude Code**, **Gemini CLI**, **Google Antigravity**, **OpenAI Codex CLI**, **Cursor**, **Windsurf**, **Zed**, and **local offline Ollama clients (LM Studio, Continue, Cline)** to your local household registers, Financial Independence (`FIRE`) & Safe Withdrawal Rate (`SWR`) projections, portfolio backtester, and 2026 U.S. retirement tax calculator (`21` tools across read-only queries, isolated `created_via_mcp = 1` sandbox/demo helpers, and dry-run import diagnostics; `31` resources; `7` prompts; `< 32 KB` response budget) with zero cloud database uploads.

No TCP port is used and you do **not** start `--mcp` manually in a terminal: register the command once below (or copy a ready-to-paste config from **Settings → Data Files, Backups & Portability → Connect AI Assistant**), and your AI app launches `python -m ebenezer --mcp` itself in the background over private local `stdio` pipes:

```bash
# Register with Claude Code CLI (local .venv) or Gemini CLI / OpenAI Codex CLI
claude mcp add ebenezer -- /path/to/ebenezer/.venv/bin/python -m ebenezer --mcp --mcp-redact-details
gemini mcp add ebenezer /path/to/ebenezer/.venv/bin/python -m ebenezer --mcp --mcp-redact-details
codex mcp add ebenezer -- /path/to/ebenezer/.venv/bin/python -m ebenezer --mcp --mcp-redact-details

# Or attach Claude Code CLI to a running Docker Compose container
claude mcp add ebenezer -- docker exec -i ebenezer python -m ebenezer --mcp --mcp-redact-details
```

`--mcp` enforces strict `PRAGMA query_only=ON` on `my_household.db` and all user-imported household files (`created_via_mcp = 0`, auto-locking on web CSV/OFX/SimpleFIN/backup/SQLite imports so the AI cannot edit or delete your real data), restricts MCP sandbox writes strictly to `created_via_mcp = 1` sandboxes/clones/demos (`update_mcp_datafile`, `export_mcp_datafile_backup`), blocks `secrets.json` access, skips network warmup threads, and accepts `--mcp-redact-details` to mask payees, memos, CapEx notes, person names, and `4+`-digit account numbers while keeping `$0.01` numeric totals exact. Open **Settings → Data Files, Backups & Portability → Connect AI Assistant (Local Read-Only MCP)** for `mcpServers` JSON snippets (for Claude Desktop, Cursor, Windsurf, Zed, Antigravity, LM Studio, Continue, and Cline), browse all 21 tool schemas and quality checks on [Glama (`ebenezermoneyllc/ebenezer`)](https://glama.ai/mcp/servers/ebenezermoneyllc/ebenezer) or test them online in [Glama MCP Inspector](https://glama.ai/mcp/inspector), or read [`docs/MCP_SERVER_SPEC.md`](docs/MCP_SERVER_SPEC.md).

---

## Diagnostic Logs & Troubleshooting

Ebenezer Money writes rotating (`2 MiB × 3`), owner-only (`0600`) diagnostic logs with automatic credential redaction to `<data_dir>/logs/ebenezer.log` (and early launcher startup errors to `<data_dir>/logs/launcher-stderr.log`):

* **In-app (`127.0.0.1`):** Open **Settings → External Data Sources & Update Schedule → Network Access & Passcode → Diagnostic log file** to copy the path, view recent lines, or download `ebenezer-diagnostic.log`.
* **Command line:** Run `.venv/bin/python -m ebenezer --log-path` (or `docker compose logs -f` under Docker).
* **Default OS log paths:** `~/Library/Application Support/Ebenezer Money/logs/ebenezer.log` (macOS), `%LOCALAPPDATA%\Ebenezer Money\logs\ebenezer.log` (Windows), or `~/.ebenezer/logs/ebenezer.log` (Linux).

---

## Verification, Testing & Customizing Your Copy

I have been writing software for my own personal investments since the mid-1990s alongside decades in enterprise software engineering and data analytics. I design the architecture and domain rules directly — using frontier AI coding tools to accelerate implementation and review — and govern the Python, SQLite, and vanilla JavaScript stack with **2,400+ automated tests** (more lines of test code than application code, **90%+** overall code test coverage, and **95%+** coverage on the U.S. tax and Bellman dynamic programming Roth conversion engine), enforcing cent-exact split and paired-transfer conservation, IRS and 50-state bracket oracles, fuzz testing, and headless Chrome GUI suites.

If you clone or fork the repository to customize reports, bank CSV profiles, or household tax scenarios (including with Claude Code, Cursor, Codex, or Antigravity), [`.agents/AGENTS.md`](.agents/AGENTS.md) and the domain guides under `.agents/skills/*/SKILL.md` document the project's SQLite concurrency, accounting precision, tax rules, and UI tokens. Install development tools constrained to `requirements.lock` and run the parallel multi-core test selector after any edit:

```bash
# macOS / Linux (on Windows PowerShell, use .venv\Scripts\pip and .venv\Scripts\python)
.venv/bin/pip install --no-deps -r requirements.lock
.venv/bin/pip install -c requirements.lock -e ".[dev]"

.venv/bin/python -m autoflake --check --recursive --remove-all-unused-imports --ignore-init-module-imports ebenezer scripts tests
.venv/bin/python scripts/run_affected_tests.py
.venv/bin/python scripts/run_affected_tests.py --gui
.venv/bin/python scripts/run_affected_tests.py --release
```

Ebenezer Money is in **Public Beta (`v0.14.0`)** — please double-check numbers before acting on them, and if you spot a bank CSV/OFX edge case or a tax rule discrepancy, open a GitHub Issue with a sample or IRS/state citation (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

---

## Documentation, Governance & License

* [`LICENSE`](LICENSE) — Software source code: Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`, converting each software release to Apache 2.0 on its second anniversary; `Copyright © 2026 Ebenezer Money LLC`)
* [`NOTICE`](NOTICE) & [`.well-known/tdmrep.json`](.well-known/tdmrep.json) — Text and Data Mining (`TDMRep`, EU DSM Art. 4(3)) & commercial AI model-training reservation (affirming local `.agents/AGENTS.md` AI coding assistant and read-only `--mcp` usage as Permitted Purposes)
* [`ebenezer/data/guides/LICENSE.md`](ebenezer/data/guides/LICENSE.md) — Editorial financial guides (`ebenezer/data/guides/*`): Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 (`CC BY-NC-ND 4.0`; free to read and share unmodified non-commercially, does not convert to Apache 2.0)
* [`TRADEMARKS.md`](TRADEMARKS.md) — Trademark & brand usage policy for forks
* [`CONTRIBUTING.md`](CONTRIBUTING.md) — Bug reports, PR workflow (`FSL-1.1-ALv2` inbound = outbound), and feature proposal policy
* [`SECURITY.md`](SECURITY.md) — Responsible vulnerability disclosure (`support@ebenezermoney.com`)
* [`CHANGELOG.md`](CHANGELOG.md) — Release notes
* [`DESIGN.md`](DESIGN.md) — Architecture & product design specification
* [`docs/DEPLOYMENT_OPERATIONS.md`](docs/DEPLOYMENT_OPERATIONS.md) — Desktop launcher, Docker Compose, Tailscale/LAN, offline mode & backup runbook
* [`docs/MCP_SERVER_SPEC.md`](docs/MCP_SERVER_SPEC.md) — Local read-only stdio MCP server, privacy redaction & 21-tool / 31-resource / 7-prompt contract
* [`docs/CSV_IMPORT_SPEC.md`](docs/CSV_IMPORT_SPEC.md) — Bank, brokerage & multi-account CSV/TSV specification
* [`docs/BACKUP_JSON_SPEC.md`](docs/BACKUP_JSON_SPEC.md) — Open `ebenezer_backup_v1` JSON archive specification
* [`docs/CUSTOM_REPORTS_SPEC.md`](docs/CUSTOM_REPORTS_SPEC.md) — Declarative built-in Python reports specification
* [`docs/THIRD_PARTY_LICENSES.md`](docs/THIRD_PARTY_LICENSES.md) — Permissive SPDX dependency & vendored-asset ledger
* **Community & Q&A:** [GitHub Discussions](https://github.com/ebenezermoneyllc/ebenezer/discussions) · [GitHub Issues](https://github.com/ebenezermoneyllc/ebenezer/issues)
