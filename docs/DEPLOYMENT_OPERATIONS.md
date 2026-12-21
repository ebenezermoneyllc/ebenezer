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
* **In-App Restart & Stop Controls (`127.0.0.1` Only)**: When launched locally via the desktop launcher (`python -m ebenezer`), **Settings → Network Access & Passcode** exposes 1-click **Restart Server** (reloads edited Python files or applies updated Tailscale/LAN bindings and refreshes the page automatically) and **Stop Server** (cleanly checkpoints SQLite WAL and exits).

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

## 2. Source-Preserving Docker Compose Operation (Home Server / NAS)

[`Dockerfile`](../Dockerfile) and [`docker-compose.yml`](../docker-compose.yml) build a two-stage `python:3.12-slim` container that installs pinned dependencies from [`requirements.lock`](../requirements.lock) (`--no-deps`), preserves `ebenezer/**/*.py` source files intact under `/app/ebenezer`, runs as non-root `ebenezer` (`UID 1000`) with `0700` `/data` permissions, and binds `127.0.0.1:8080` on the host by default:

```bash
# Create the host data directory first (avoids root-owned bind mount on Linux)
mkdir -p ~/.ebenezer

# Build and start in the background (persists SQLite datafiles in ~/.ebenezer/files/*.db)
docker compose up -d --build

# If port 8080 is already busy on the host:
# PORT=8081 docker compose up -d --build

# Inspect container health & logs, or stop cleanly
docker compose ps
docker compose logs -f
docker compose down
```

If Docker fails pulling `python:3.12-slim` with `401 Unauthorized` (common with stale Docker Hub credentials in macOS Keychain / Colima), run `docker logout` and retry.

* **First-Run Docker Passcode**: Because Docker bridge traffic arrives inside the container from a non-loopback virtual IP (`172.x` / `192.168.x`), opening `http://127.0.0.1:8080` displays the local passcode prompt and initializes `~/.ebenezer/secrets.json` (`0600`). Read `network_auth.passcode` from `~/.ebenezer/secrets.json`, or run:
  ```bash
  docker compose exec ebenezer python -c "from ebenezer.secrets_store import get_network_access_credentials_record; print(get_network_access_credentials_record()[0])"
  ```
* **Multi-Datafile Isolation**: `docker-compose.yml` mounts `~/.ebenezer:/data` on every OS (separate from macOS's `~/Library/Application Support/Ebenezer Money/` and Windows' `%LOCALAPPDATA%\Ebenezer Money\`) and sets `EBENEZER_DATA_DIR=/data` without pinning `EBENEZER_DB_PATH`, enabling full multi-datafile switching (`/data/files/<slug>.db`) and isolated **`Demo: …`** scenarios inside the container.

---

## 3. Private VPN (`Tailscale`) & Home LAN Browser Access

By default, both `python -m ebenezer` and `docker-compose.yml` bind strictly to `127.0.0.1` (`loopback`) so no other device on your Wi-Fi network can reach your household registers.

To open Ebenezer Money from a phone, tablet, or secondary laptop over **Tailscale** (`100.x.y.z`) or your private home LAN:

1. **Desktop Launch (`python -m ebenezer` or Local App Icon)**:
   - Open **Settings → External Data Sources & Update Schedule → Network Access & Passcode**, set **Local Access Passcode**, choose your **Tailscale** (`100.x.y.z`) or **Home LAN** bind mode, and click **Restart Server** right in Settings (from `127.0.0.1`). Non-loopback requests require an HMAC-SHA256 passcode session cookie with sliding-window brute-force throttling and strict Content-Security-Policy (`script-src 'self'`, `connect-src 'self'`).
2. **Docker Compose Launch (`HOST` Override)**:
   - Configure a **Local Access Passcode** in **Settings** first, then bind Docker Compose exclusively to your machine's Tailscale IPv4 address:

```bash
HOST=100.64.0.12 PORT=8080 docker compose up -d
```

---

## 4. Settled Market Quote Polling & Air-Gapped Offline Mode

* **Settled NYSE Daily Updates (`Daily` vs. `Manual`)**: In `Daily` mode, Ebenezer Money polls public Yahoo Finance daily bars and post-`2000` 13-week Treasury Bill yields (`^IRX`, layered over bundled `1934–1999` `pre2000_tb3ms_yields.json`) after NYSE closing settlement (`16:20 ET`, or `13:20 ET` on early-close sessions) once your household time zone reaches `daily_update_time`. Switch **Refresh prices** to `Only when I press Refresh` and **Intraday quote refresh (market hours)** to `Manual only (on Refresh)` in **Settings** for strictly on-demand network requests.
* **100% Air-Gapped Offline Mode (`EBENEZER_OFFLINE_MARKET_DATA=1`)**: Setting `EBENEZER_OFFLINE_MARKET_DATA=1` blocks all outbound market and yield network requests at the transport gate while keeping full register entry, CSV/TSV and OFX/QFX statement imports, reconciliation, and existing-price simulations operational.

---

## 5. Backups, Open Data Portability & Upgrade Verification

1. **Routine Household Backups**:
   - Export lossless [`ebenezer_backup_v1`](BACKUP_JSON_SPEC.md) `.json` archives (`GET /api/backup/export`) and itemized `.csv` spreadsheets (`transactions.csv`, `positions.csv`, `projections-schedule.csv`) anytime from **Settings**, or back up `<data_dir>/files/*.db` directly after stopping the server (or via **Export Backup** while running live under SQLite WAL).
2. **Upgrading From GitHub (`git pull`)**:
   - Pull new commits or release tags directly inside your cloned `ebenezer` directory and refresh pinned packages if `requirements.lock` changed (any post-launch SQLite schema migration automatically writes `<datafile>.db.bak.<prior_version>` before running):

```bash
git pull
.venv/bin/pip install --no-deps -r requirements.lock   # or: docker compose up -d --build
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

## 6. Maintainer Release Checklist (GitHub Release + Cloudflare Pages Static Demo)

Follow this checklist whenever publishing a new tagged release to `github.com/ebenezermoneyllc/ebenezer` and updating `ebenezermoney.com`:

1. **Bump Version & Update Changelog**:
   - Update `__version__` in [`ebenezer/__init__.py`](../ebenezer/__init__.py) (strict numeric `MAJOR.MINOR.PATCH` SemVer) and add release notes at the top of [`CHANGELOG.md`](../CHANGELOG.md).
2. **Run Full Verification & Tag Release**:
   - Run `autoflake --check`, `.venv/bin/python scripts/build_brand_assets.py --check`, and `.venv/bin/python scripts/run_affected_tests.py --release` across `N − 2` cores.
   - Commit, tag `v<version>`, push to GitHub, and publish the GitHub Release notes.
3. **Rebuild & Publish Static Showcase (`ebenezermoney.com`)**:
   - Rebuild the zero-backend Cloudflare Pages bundle into `dist/static_demo/` and deploy to the `ebenezermoney` Pages project (always passing `--branch main` when deploying from a non-`main` local branch so Cloudflare updates production rather than only a preview URL):

```bash
.venv/bin/python scripts/build_static_demo.py --site-url https://ebenezermoney.com
npx wrangler whoami
npx wrangler pages deploy dist/static_demo --project-name ebenezermoney --branch main
```
