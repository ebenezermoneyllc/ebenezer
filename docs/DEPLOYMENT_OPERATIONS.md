# Ebenezer Money Deployment & Operations Runbook

*Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`) — Copyright © 2026 Ebenezer Money LLC.*

I maintain this runbook to document local Python and source-preserving Docker Compose operation across `macOS`, `Windows`, `Linux`, and private home servers or NAS devices (`Tailscale`), along with daily market polling, datafile backups, and upgrade verification.

---

## 1. Local Python Virtual Environment & Native Desktop Launcher Setup

Ebenezer Money runs as a single-worker 64-bit Python 3.12+ process (`FastAPI` + local `SQLite` WAL + zero-build browser UI) with zero external database servers or cloud accounts.

### Getting the Code (Download ZIP or Git Clone)

* **Download ZIP (no Git or GitHub account required)**: On `https://github.com/ebenezermoneyllc/ebenezer`, click **`<> Code → Download ZIP`** (or download the source `.zip` from **Releases**), unzip it into a **permanent folder** outside `Downloads` (e.g. `~/ebenezer` or `C:\Users\<YourName>\ebenezer`), and open a terminal in that folder. To upgrade later, replace the code folder with the new ZIP and re-run `scripts/install_launcher.py --setup` (your SQLite household datafiles live outside the code folder in OS app-data and remain untouched).
* **Or clone with Git**: `git clone https://github.com/ebenezermoneyllc/ebenezer.git && cd ebenezer` (upgrade later with `git pull` + `.venv/bin/pip install --no-deps -r requirements.lock`).

### Option A: One-Command Native Desktop App Launcher (macOS, Windows, Linux)

```bash
# macOS / Linux (creates .venv, installs requirements.lock, and creates a local app icon;
# prompts interactively for Desktop shortcut and background start-at-login):
python3 scripts/install_launcher.py --setup

# Non-interactive flags (also supports --remove-start-at-login and --uninstall):
.venv/bin/python scripts/install_launcher.py --desktop --start-at-login
```

```powershell
# Windows PowerShell (creates Start Menu shortcut invoking .venv\Scripts\pythonw.exe):
py -3 scripts\install_launcher.py --setup
```

* **Zero Gatekeeper / SmartScreen Warnings & Live Source**: Because `scripts/install_launcher.py` creates `/Applications/Ebenezer Money.app` (falling back to `~/Applications` on non-admin macOS accounts), Start Menu/Desktop `.lnk` shortcuts (Windows), or `~/.local/share/applications/ebenezer-money.desktop` (Linux) locally on your computer, it never triggers downloaded-binary malware prompts and always runs directly against your live Python source checkout.
* **In-App Restart & Stop Controls**: When launched via `python -m ebenezer`, **Settings → Network Access & Passcode** exposes 1-click **Restart Server** on both `127.0.0.1` and passcode-authenticated Tailscale/LAN sessions (reloads updated Python files or network bindings and refreshes automatically, warning before restarting into `127.0.0.1`-only mode remotely) alongside `127.0.0.1`-only **Stop Server** (cleanly checkpoints SQLite WAL and exits).

### Option B: Direct Command-Line Execution

```bash
# 1. Confirm Python 3.12+ (macOS's built-in /usr/bin/python3 is 3.9; use python3.12 / python3.13 if needed)
python3 --version

# 2. Create a local virtual environment and install pinned runtime (+ optional test) dependencies
python3 -m venv .venv
.venv/bin/pip install --no-deps -r requirements.lock
.venv/bin/pip install -c requirements.lock -e ".[dev]"

# 3. Launch Ebenezer Money on 127.0.0.1:8080 and open your default browser (Ctrl+C to stop)
.venv/bin/python -m ebenezer

# Headless launch (skips auto-opening a browser window)
.venv/bin/python -m ebenezer --no-browser
```

* **Single-Instance Lock & Automatic Port Fallback**: `python -m ebenezer` acquires an OS lock in `<data_dir>/ebenezer.lock`. If Ebenezer Money is already running on your machine, launching it again hands focus cleanly to the active local URL; if port `8080` is occupied by another service, it automatically binds a free localhost port.
* **Default OS Data Directories (`EBENEZER_DATA_DIR`)**:
  * **macOS**: `~/Library/Application Support/Ebenezer Money/files/*.db`
  * **Windows**: `%LOCALAPPDATA%\Ebenezer Money\files\*.db`
  * **Linux**: `~/.ebenezer/files/*.db`
* **Diagnostic & Startup Logs (`<data_dir>/logs/`)**:
  * Rotating runtime & Uvicorn log (`2 MiB × 3`, `0600`, credentials redacted): `<data_dir>/logs/ebenezer.log` (plus `<data_dir>/logs/launcher-stderr.log` for windowless launcher startup crashes).
  * Print the resolved log path anytime without acquiring `ebenezer.lock`: `.venv/bin/python -m ebenezer --log-path`, or inspect/download recent lines from `127.0.0.1` in **Settings → Network Access & Passcode → Diagnostic log file**.

---

## 2. Pre-Built Multi-Arch GHCR & Source-Preserving Docker Compose Operation (Home Server / NAS)

[`.github/workflows/docker-publish.yml`](../.github/workflows/docker-publish.yml) publishes pre-built `linux/amd64` and native `linux/arm64` images to `ghcr.io/ebenezermoneyllc/ebenezer:latest` (plus `:<X.Y.Z>` and `:<X.Y>` on tagged releases) from [`Dockerfile`](../Dockerfile), installing pinned dependencies from [`requirements.lock`](../requirements.lock) (`--no-deps`), preserving `ebenezer/**/*.py` source files intact under `/app/ebenezer`, and running as non-root `ebenezer` (`UID 1000`) with `0700` `/data` permissions.

[`docker-compose.yml`](../docker-compose.yml) works either inside a Git checkout or as a standalone copy-paste `compose.yaml` in Portainer, Dockge, Unraid, Synology, or any empty folder without `git clone`:

```yaml
services:
  ebenezer:
    image: ghcr.io/ebenezermoneyllc/ebenezer:latest
    container_name: ebenezer
    ports:
      - "${HOST:-127.0.0.1}:${PORT:-8080}:8080"
    volumes:
      - ebenezer_data:/data
    environment:
      - EBENEZER_DATA_DIR=/data
    restart: unless-stopped

volumes:
  ebenezer_data:
```

```bash
# Pull the pre-built multi-arch GHCR image and start in the background
docker compose up -d

# Headless home server, NAS, Portainer, or Tailscale host (or if port 8080 is busy):
# HOST=0.0.0.0 PORT=8080 docker compose up -d
# HOST=100.64.0.12 PORT=8080 docker compose up -d

# Print the initial browser access passcode
docker exec ebenezer python -m ebenezer --print-passcode

# Inspect container health & logs, upgrade, or stop cleanly
docker compose ps
docker compose logs -f
docker compose pull && docker compose up -d
docker compose down
```

* **First-Run Docker Passcode (`--print-passcode`)**: Because Docker bridge traffic arrives inside the container from a non-loopback virtual IP (`172.x` / `192.168.x`), opening `http://127.0.0.1:8080` displays the local passcode prompt. Run `docker exec ebenezer python -m ebenezer --print-passcode` to print the passcode from `/data/secrets.json` (`0600`) without acquiring `ebenezer.lock` or writing secrets to container logs (if you use a host bind mount such as `~/.ebenezer:/data`, you can also read `network_auth.passcode` directly from `~/.ebenezer/secrets.json`).
* **Named Volume (`ebenezer_data:/data`) & Existing `~/.ebenezer:/data` Bind Mounts**: `docker-compose.yml` defaults to a named Docker volume (`ebenezer_data:/data`) so non-root `UID 1000` (`ebenezer:ebenezer`) owns `/data` automatically across Linux, NAS appliances, macOS, and Windows without `PermissionError` on root-created host directories, while omitting `EBENEZER_DB_PATH` so multi-datafile switching (`/data/files/<slug>.db`) and isolated **`Demo: …`** scenarios work inside the container. Existing `0.10.x` Docker setups with data in `~/.ebenezer` can either keep `volumes: - ~/.ebenezer:/data` in their local compose file or export an `ebenezer_backup_v1` JSON archive and import it into `ebenezer_data`.
* **Building Local Python/JS Edits From Source**: When testing local repository changes inside Docker instead of pulling GHCR, uncomment `build: .` in `docker-compose.yml` and run `docker compose up -d --build` (or run `docker build -t ebenezer:local .`). If Docker fails pulling `python:3.12-slim` during a local build with `401 Unauthorized` from stale Docker Hub credentials, run `docker logout` and retry.

---

## 3. Private VPN (`Tailscale`) & Home LAN Browser Access

By default, both `python -m ebenezer` and `docker-compose.yml` bind strictly to `127.0.0.1` (`loopback`) so no other device on your Wi-Fi network can reach your household registers.

To open Ebenezer Money from a phone, tablet, or secondary laptop over **Tailscale** (`100.x.y.z`) or your private home LAN:

1. **Desktop Launch (`python -m ebenezer` or Local App Icon)**:
   - Open **Settings → External Data Sources & Update Schedule → Network Access & Passcode**, set **Local Access Passcode**, choose your **Tailscale** (`100.x.y.z`) or **Home LAN** bind mode, and click **Restart Server** right in Settings (from `127.0.0.1`). Non-loopback requests require an HMAC-SHA256 passcode session cookie with sliding-window brute-force throttling and strict Content-Security-Policy (`script-src 'self'`, `connect-src 'self'`).
2. **Docker Compose Launch (`HOST` Override)**:
   - Print your initial passcode via `docker exec ebenezer python -m ebenezer --print-passcode` (and optionally set a custom **Local Access Passcode** in **Settings**), then bind Docker Compose to your machine's Tailscale IPv4 address (or `HOST=0.0.0.0` on a private home LAN / Portainer host):

```bash
HOST=100.64.0.12 PORT=8080 docker compose up -d
```

---

## 4. Settled Market Quote Polling & Air-Gapped Offline Mode

* **Settled NYSE Daily Updates (`Daily` vs. `Manual`)**: In `Daily` mode, Ebenezer Money polls public Yahoo Finance daily bars and post-`2000` 13-week Treasury Bill yields (`^IRX`, layered over bundled `1934–1999` `pre2000_tb3ms_yields.json`) after NYSE closing settlement (`16:20 ET`, or `13:20 ET` on early-close sessions) once your household time zone reaches `daily_update_time`. Switch **Refresh prices** to `Only when I press Refresh` and **Intraday quote refresh (market hours)** to `Manual only (on Refresh)` in **Settings** for strictly on-demand network requests.
* **Optional SimpleFIN Bridge Bank Sync**: Enable **SimpleFIN Bank Sync** under **Settings → External Data Sources & Update Schedule**, click **Configure SimpleFIN bank sync…**, paste your one-time SimpleFIN Setup Token (exchanged once and stored locally in `<data_dir>/secrets.json`), and click **Preview accounts** to map each bank or brokerage feed to an open Ebenezer Money account. Initial pulls request SimpleFIN's recommended ~6-week (`43`-day) window, and subsequent pulls request incremental activity since each mapped account's last download (with a `14`-day settlement overlap, or from `last_reconciled_date` after a Quicken/Moneydance migration), syncing automatically on your daily update schedule or on demand via the top-bar **Refresh** button and **Download data & update all**.
* **100% Air-Gapped Offline Mode (`EBENEZER_OFFLINE_MARKET_DATA=1`)**: Setting `EBENEZER_OFFLINE_MARKET_DATA=1` blocks all outbound market and yield network requests at the transport gate while keeping full register entry, CSV/TSV and OFX/QFX statement imports, reconciliation, and existing-price simulations operational.

---

## 4b. Local Read-Only MCP Server (`--mcp` & `--mcp-redact-details`)

Ebenezer Money ships a built-in stdio JSON-RPC 2.0 MCP server (`21` tools: `12` read, `7` simulate/sandbox, `2` import assist; `31` resources; `7` prompts; see [`docs/MCP_SERVER_SPEC.md`](MCP_SERVER_SPEC.md)) that runs concurrently with the desktop/Docker web server under SQLite WAL mode without acquiring `ebenezer.lock`:

```bash
# 1. Local Python .venv
.venv/bin/python -m ebenezer --mcp --mcp-redact-details

# 2. Running Docker Compose container
docker exec -i ebenezer python -m ebenezer --mcp --mcp-redact-details

# 3. Standalone OCI container mounting the named ebenezer_data volume
docker run -i --rm -v ebenezer_data:/data -e EBENEZER_DATA_DIR=/data \
  ghcr.io/ebenezermoneyllc/ebenezer:0.14.0 python -m ebenezer --mcp --mcp-redact-details
```

* **SQLite Provenance Guard (`created_via_mcp`) & Privacy**: `--mcp` checks `system_state.created_via_mcp` via `is_mcp_writable_db_file` read-only URI probing (`PRAGMA query_only=ON` on `my_household.db` and all `created_via_mcp = 0` user files; writes permitted strictly on `created_via_mcp = 1` sandboxes/clones/demos via `update_mcp_datafile`, `create_scenario_datafile`, `load_demo_datafile`, or empty-dir startup initialization, while Web UI `CSV`/`OFX`/`SimpleFIN`/backup/SQLite imports automatically lock datafiles to `created_via_mcp = 0`), skips intraday warmup threads, and exposes zero delete tools or `secrets.json` access. `export_mcp_datafile_backup` exports lossless 3-tier `< 32 KB` backups strictly from `created_via_mcp = 1` datafiles (`ebenezer_backup_v1` or `ebenezer_backup_v1_gzip_b64`). Passing `--mcp-redact-details` masks `person_1_name`/`person_2_name`, `capex_items.notes`, `payee_rules`, `gdrive_sync_path`, host `db_path`, `payee`, `memo`, `external_id`, and `4+`-digit account numbers to `"••••"` while preserving `$0.01` numeric parity (including restore-safe backup normalization).
* **1-Click Client Config**: From `127.0.0.1`, **Settings → Data Files, Backups & Portability → Connect AI Assistant (Local Read-Only MCP)** renders copyable configs for Claude Desktop, Claude Code CLI, Cursor/Windsurf, and Generic MCP JSON.

---

## 5. Backups, Open Data Portability & Upgrade Verification

1. **Routine Household Backups**:
   - Export lossless [`ebenezer_backup_v1`](BACKUP_JSON_SPEC.md) `.json` archives (`GET /api/backup/export`) and itemized `.csv` spreadsheets (`transactions.csv`, `positions.csv`, `projections-schedule.csv`) anytime from **Settings**, or back up `<data_dir>/files/*.db` directly after stopping the server (or via **Export Backup** while running live under SQLite WAL).
2. **Upgrading From GHCR or GitHub (`docker compose pull` / `git pull`)**:
   - For pre-built GHCR containers, pull the latest multi-arch image and recreate the container; for Git checkouts, pull new commits or release tags inside your `ebenezer` directory and refresh pinned packages if `requirements.lock` changed (any post-launch SQLite schema migration automatically writes `<datafile>.db.bak.<prior_version>` before running):

```bash
# Pre-built GHCR Docker image:
docker compose pull && docker compose up -d

# Local Python .venv checkout (or `docker compose up -d --build` when building local edits):
git pull
.venv/bin/pip install --no-deps -r requirements.lock
```

3. **Verifying Local Edits & Upgrades**:
   - I consult [`.agents/AGENTS.md`](../.agents/AGENTS.md) and [`CHANGELOG.md`](../CHANGELOG.md) before modifying code or pulling new releases, then run the AST symbol-aware and tab-scoped parallel verification runner across `N − 2` CPU cores:

```bash
# 1. Check for unused imports across modified Python files
.venv/bin/python -m autoflake --check --recursive --remove-all-unused-imports --ignore-init-module-imports ebenezer scripts tests

# 2. Fast Tier-1 backend/domain tests for your current Git diff (symbol-aware on config.py / models.py)
.venv/bin/python scripts/run_affected_tests.py

# 3. When frontend HTML, CSS, or JS changed, run affected Tier-1 + tab-scoped GUI suites together once
.venv/bin/python scripts/run_affected_tests.py --gui

# 4. Or run strictly the 11 GUI suites after Tier-1 backend checks have already passed
.venv/bin/python scripts/run_affected_tests.py --gui-only
```

---

## 6. Maintainer Release Checklist (GitHub Release, Multi-Arch GHCR Container, MCP Registry & Cloudflare Pages)

Every runtime push to `main` (`ebenezer/**`, [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore), [`docker-compose.yml`](../docker-compose.yml), [`server.json`](../server.json), `docs/**`, [`pyproject.toml`](../pyproject.toml), [`requirements.lock`](../requirements.lock), [`LICENSE`](../LICENSE), or [`.github/workflows/docker-publish.yml`](../.github/workflows/docker-publish.yml)) automatically triggers GitHub Actions `docker-publish.yml` to build native `linux/amd64` and `linux/arm64` images, verify `HEALTHCHECK` + `--print-passcode` + `POST /api/auth/unlock` + container stdio MCP JSON-RPC (`--mcp --mcp-redact-details`), and update `ghcr.io/ebenezermoneyllc/ebenezer:latest` and `:sha-<7char>` (never push local single-arch builds manually to GHCR). Watch `gh run list --workflow=docker-publish.yml` / `gh run watch <run-id> --exit-status` after pushing to `main` to confirm `:latest` stays synchronized with `main`.

Follow this checklist whenever publishing a new tagged release to `github.com/ebenezermoneyllc/ebenezer` and updating `ebenezermoney.com`:

1. **Bump Version, `server.json` & Update Changelog**:
   - Update `__version__` in [`ebenezer/__init__.py`](../ebenezer/__init__.py) (strict numeric `MAJOR.MINOR.PATCH` SemVer), sync [`server.json`](../server.json) (`version` and `ghcr.io/ebenezermoneyllc/ebenezer:<version>`), and add release notes at the top of [`CHANGELOG.md`](../CHANGELOG.md).
2. **Run Full Verification, Tag Release, Watch Multi-Arch GHCR & Verify MCP Registry**:
   - Run `autoflake --check`, `.venv/bin/python scripts/build_brand_assets.py --check`, `.venv/bin/python scripts/run_affected_tests.py --release` across `N − 2` cores, and a live `docker build` + `docker run -i --rm ... python -m ebenezer --mcp --mcp-redact-details` JSON-RPC smoke check.
   - Commit, create annotated tag `v<version>`, push `git push origin main v<version>`, publish the GitHub Release notes, and watch [`.github/workflows/docker-publish.yml`](../.github/workflows/docker-publish.yml) finish green (`gh run watch --exit-status`) so `ghcr.io/ebenezermoneyllc/ebenezer` publishes `:latest`, `:<version>`, and `:<major>.<minor>` (with `index:io.modelcontextprotocol.server.name=io.github.ebenezermoneyllc/ebenezer`) and `publish-mcp-registry` publishes `io.github.ebenezermoneyllc/ebenezer` to `registry.modelcontextprotocol.io` via GitHub OIDC (`mcp-publisher`).
   - Verify the live `registry.modelcontextprotocol.io` API entry and pull/test `ghcr.io/ebenezermoneyllc/ebenezer:<version>` via `docker run -i --rm ... python -m ebenezer --mcp --mcp-redact-details`.
   - **If `ebenezer/mcp/*` tool, resource, or prompt schemas changed** (not needed on routine app/UI/tax patches): open `https://glama.ai/mcp/servers/ebenezermoneyllc/ebenezer/admin/dockerfile`, click **Build / Deploy**, and click **Create Release** (`<version>`) so Glama's hosted tool-schema catalog updates to the latest commit.
3. **Rebuild & Publish Static Showcase (`ebenezermoney.com`)**:
   - Rebuild the zero-backend Cloudflare Pages bundle into `dist/static_demo/` and deploy to the `ebenezermoney` Pages project (always passing `--branch main` when deploying from a non-`main` local branch so Cloudflare updates production rather than only a preview URL):

```bash
.venv/bin/python scripts/build_static_demo.py --site-url https://ebenezermoney.com
npx wrangler whoami
npx wrangler pages deploy dist/static_demo --project-name ebenezermoney --branch main
```
