"""
Integration and specification tests for:
1. Empirical EOD market data bundle & aligned price matrix
2. Ebenezer Money Source-Available Personal License, source-preserving Dockerfile CMD boot & JS syntax checks
3. Strict CSV column mapper, per-account saved mapping, atomic 1-based line error rollback & Zero-PII AI prompt
4. Tab-delimited (.tsv / .txt) auto-detection, multi-account auto-creation & transfer linking
5. Published docs/BACKUP_JSON_SPEC.md round-trip synchronization
"""
from ebenezer.finance.date_utils import eastern_today

from datetime import timedelta
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest

from ebenezer.database import (
    compute_account_ledgers,
    create_account,
    create_transaction,
    export_backup_dict,
    get_system_state,
    get_user_profile,
    import_backup_dict,
    init_database,
    list_accounts,
    list_transactions,
    update_user_profile,
)
from ebenezer.ingestion import (
    CSVValidationError,
    import_csv_transactions,
    import_ofx_transactions,
    inspect_csv_headers_and_preview,
    sync_simplefin_transactions,
)
from tests.eod_test_fixture import OFFLINE_EOD_FIXTURE_PATH, load_offline_eod_fixture
from ebenezer.main import app
from ebenezer.market_data import (
    ensure_market_data_seeded,
    load_aligned_price_matrix,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_empirical_eod_bundle_integrity(tmp_db_path: Path):
    dataset = load_offline_eod_fixture()
    expected_etfs = {
        "SPY",
        "VOO",
        "VTI",
        "VXUS",
        "VEA",
        "VWO",
        "VT",
        "QQQ",
        "DIA",
        "SCHD",
        "VIG",
        "VYM",
        "VBR",
        "IWM",
        "IWN",
        "AVUV",
        "VNQ",
        "BND",
        "AGG",
        "BNDX",
        "TLT",
        "VTIP",
        "GLD",
        "DBC",
        "BIL",
    }
    assert expected_etfs.issubset(set(dataset["tickers"].keys()))
    assert len(dataset["rf_by_month"]) >= 250

    for sym in ("SPY", "VXUS", "BND", "AVUV"):
        bars = dataset["tickers"][sym]
        assert len(bars) > 1000
        dates = [row[0] for row in bars]
        assert dates == sorted(dates), f"Unsorted dates in {sym}"
        prices = np.array([[row[1], row[2], row[3]] for row in bars], dtype=float)
        assert np.all(np.isfinite(prices)) and np.all(prices > 0.0)

    dates, close_by_ticker, open_by_ticker, rf_vec, meta = load_aligned_price_matrix(
        ["SPY", "VXUS", "BND"],
        db_path=tmp_db_path,
    )
    assert meta["limiting_ticker"] == "VXUS"
    assert meta["start_date"] == dates[0] == "2011-01-28"
    assert meta["end_date"] == dates[-1]
    assert set(close_by_ticker.keys()) == {"SPY", "VXUS", "BND"}
    assert set(open_by_ticker.keys()) == {"SPY", "VXUS", "BND"}
    assert close_by_ticker["SPY"].shape == (len(dates),)
    assert open_by_ticker["SPY"].shape == (len(dates),)
    assert rf_vec.shape == (len(dates),)

    spy_close = close_by_ticker["SPY"]
    assert meta["trading_days"] == str(len(dates))
    assert meta["sample_years"] == f"{len(dates) / 252.0:.2f}"
    assert float(spy_close[-1]) > float(spy_close[0])
    spy_vol_pct = float(np.std(np.diff(np.log(spy_close))) * np.sqrt(252.0) * 100.0)
    assert 5.0 < spy_vol_pct < 40.0

    with pytest.raises(ValueError, match="insufficient empirical price history"):
        load_aligned_price_matrix(["SPY", "ZZZZ_FAKE_SYM"], db_path=tmp_db_path)

    with TestClient(app) as client:
        eod_full = client.get("/api/market-feed/eod", headers={"Accept-Encoding": "gzip"})
        assert eod_full.status_code == 200
        assert "SPY" in eod_full.json()["tickers"]

        eod_sub = client.get("/api/market-feed/eod?tickers=VTI,BND")
        assert eod_sub.status_code == 200
        assert set(eod_sub.json()["tickers"].keys()) == {"VTI", "BND"}

        eod_cash_only = client.get("/api/market-feed/eod?tickers=CASH")
        assert eod_cash_only.status_code == 400

        eod_unknown = client.get("/api/market-feed/eod?tickers=ZZZZ_FAKE_SYM")
        assert eod_unknown.status_code == 400


def test_source_available_license_dockerfile_and_js_syntax(tmp_path: Path):
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Functional Source License, Version 1.1, ALv2 Future License" in license_text
    assert "FSL-1.1-ALv2" in license_text
    assert "Copyright © 2026 Ebenezer Money LLC" in license_text
    assert "Competing Use" in license_text
    assert "Apache License, Version 2.0" in license_text
    assert " ".join(license_text.split()).endswith(
        "See the License for the specific language governing permissions and limitations under the License."
    )
    assert (REPO_ROOT / "TRADEMARKS.md").is_file()
    assert (REPO_ROOT / "CONTRIBUTING.md").is_file()
    guides_license_path = REPO_ROOT / "ebenezer" / "data" / "guides" / "LICENSE.md"
    assert guides_license_path.is_file()
    guides_license_text = guides_license_path.read_text(encoding="utf-8")
    assert "CC BY-NC-ND 4.0" in guides_license_text
    assert "Ebenezer Money LLC" in guides_license_text
    for forbidden_tok in ("PolyForm", "MIT License", "decompile", "bytecode", "30-day"):
        assert forbidden_tok.lower() not in license_text.lower()
    assert "AFFERO" not in license_text.upper()

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = { text = "FSL-1.1-ALv2" }' in pyproject_text
    assert "https://github.com/ebenezermoneyllc/ebenezer" in pyproject_text
    assert '"data/samples/*.json"' in pyproject_text
    assert '"data/legal/*.md"' in pyproject_text
    assert "PolyForm" not in pyproject_text

    from ebenezer.config import APP_LICENSE

    assert (
        APP_LICENSE
        == "Functional Source License, Version 1.1, Apache 2.0 Future License (FSL-1.1-ALv2) — Copyright © 2026 Ebenezer Money LLC"
    )

    for doc_rel in (
        "README.md",
        "DESIGN.md",
        "ebenezer/data/legal/terms.md",
    ):
        text = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
        assert "FSL-1.1-ALv2" in text and "Ebenezer Money LLC" in text, (
            f"Missing FSL-1.1-ALv2 / Ebenezer Money LLC reference in {doc_rel}"
        )
        assert "Source-Available Personal License" not in text, (
            f"Stale Source-Available Personal License reference in {doc_rel}"
        )
        assert "PolyForm" not in text, f"Stale PolyForm reference in {doc_rel}"
        assert "Dual Open-Source" not in text
        assert "AGPLv3" not in text

    csv_spec = REPO_ROOT / "docs" / "CSV_IMPORT_SPEC.md"
    backup_spec = REPO_ROOT / "docs" / "BACKUP_JSON_SPEC.md"
    assert csv_spec.is_file() and csv_spec.stat().st_size > 1500
    assert backup_spec.is_file() and backup_spec.stat().st_size > 1500

    # Verify source-preserving package execution matching the multi-stage Dockerfile
    pkg_stage = tmp_path / "source_stage"
    pkg_copy = pkg_stage / "ebenezer"
    shutil.copytree(
        REPO_ROOT / "ebenezer",
        pkg_copy,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    assert len(list(pkg_copy.rglob("*.py"))) >= 40

    bc_data_dir = tmp_path / "source_data"
    bc_data_dir.mkdir(parents=True, exist_ok=True)
    bc_env = dict(os.environ)
    bc_env["PYTHONPATH"] = str(pkg_stage)
    bc_env["PYTHONDONTWRITEBYTECODE"] = "1"
    bc_env["EBENEZER_DATA_DIR"] = str(bc_data_dir)
    bc_env["EBENEZER_DB_PATH"] = str(bc_data_dir / "src.db")
    bc_env["EBENEZER_SNAPSHOT_PATH"] = str(bc_data_dir / "src_snap.json")
    bc_env["EBENEZER_OFFLINE_MARKET_DATA"] = "1"
    bc_env["EBENEZER_OFFLINE_EOD_PATH"] = str(OFFLINE_EOD_FIXTURE_PATH)
    smoke = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import ebenezer.main as m; "
                "assert m.__file__.endswith('.py'), m.__file__; "
                "from fastapi.testclient import TestClient; "
                "c = TestClient(m.app); "
                "r = c.get('/api/runtime-config'); "
                "assert r.status_code == 200 and 'FSL-1.1-ALv2' in r.json()['license']"
            ),
        ],
        cwd=str(pkg_stage),
        env=bc_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert smoke.returncode == 0, f"Source-preserving package boot failed: {smoke.stderr}"

    # Parse exec-form CMD JSON argv and boot locally against source stage to verify runtime flags/health
    import httpx
    import socket
    import time

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        cmd_port = int(sock.getsockname()[1])

    raw_cmd_json: list[str] = []
    for raw_ln in (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        stripped_ln = raw_ln.strip()
        if stripped_ln.upper().startswith("CMD "):
            raw_cmd_json = json.loads(stripped_ln[4:].strip())
    assert isinstance(raw_cmd_json, list) and len(raw_cmd_json) >= 2

    local_argv: list[str] = []
    idx_arg = 0
    while idx_arg < len(raw_cmd_json):
        tok = str(raw_cmd_json[idx_arg])
        if idx_arg == 0 and tok == "uvicorn":
            local_argv.extend([sys.executable, "-m", "uvicorn"])
        elif tok == "--host" and idx_arg + 1 < len(raw_cmd_json):
            local_argv.extend(["--host", "127.0.0.1"])
            idx_arg += 1
        elif tok == "--port" and idx_arg + 1 < len(raw_cmd_json):
            local_argv.extend(["--port", str(cmd_port)])
            idx_arg += 1
        else:
            local_argv.append(tok)
        idx_arg += 1

    cmd_env = dict(bc_env)
    cmd_env["EBENEZER_DISABLE_BACKGROUND_POLLING"] = "1"
    cmd_env["NO_PROXY"] = "127.0.0.1,localhost"
    cmd_env["no_proxy"] = "127.0.0.1,localhost"
    for pkey in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        cmd_env.pop(pkey, None)

    cmd_proc = subprocess.Popen(
        local_argv,
        cwd=str(pkg_stage),
        env=cmd_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_cmd_url = f"http://127.0.0.1:{cmd_port}"
        with httpx.Client(trust_env=False, timeout=2.0) as hc:
            deadline = time.monotonic() + 15.0
            ready = False
            while time.monotonic() < deadline:
                if cmd_proc.poll() is not None:
                    _, err_out = cmd_proc.communicate(timeout=2)
                    raise AssertionError(f"Parsed CMD uvicorn exited early ({cmd_proc.returncode}): {err_out}")
                try:
                    rev_r = hc.get(f"{base_cmd_url}/api/state/revision")
                    if rev_r.status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    time.sleep(0.08)
            assert ready, "Timed out waiting for parsed CMD uvicorn health on /api/state/revision"

            # Verify untrusted proxied Host and spoofed X-Forwarded-Proto are rejected at runtime
            bad_host_r = hc.get(
                f"{base_cmd_url}/api/state/revision",
                headers={"Host": "ebenezer.local", "X-Forwarded-Proto": "https"},
            )
            assert bad_host_r.status_code == 403

            spoof_proto_r = hc.patch(
                f"{base_cmd_url}/api/profile",
                headers={
                    "Origin": f"https://127.0.0.1:{cmd_port}",
                    "X-Forwarded-Proto": "https",
                },
                json={"household_size": 1},
            )
            assert spoof_proto_r.status_code == 403

            pgrep_bin = shutil.which("pgrep")
            if pgrep_bin:
                children = subprocess.run(
                    [pgrep_bin, "-P", str(cmd_proc.pid)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                child_pids = [ln.strip() for ln in children.stdout.splitlines() if ln.strip()]
                assert child_pids == [], f"Expected single-worker process (0 children), got {child_pids}"
    finally:
        cmd_proc.terminate()
        try:
            cmd_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            cmd_proc.kill()
            cmd_proc.wait(timeout=2.0)

    node_bin = shutil.which("node")
    assert node_bin is not None
    assert not (REPO_ROOT / "ebenezer/static/js/app.js").exists()
    js_files = sorted(
        p for p in (REPO_ROOT / "ebenezer/static/js").rglob("*.js") if "vendor" not in p.parts
    )
    assert {p.name for p in js_files} >= {
        "eb_core.js",
        "eb_dialogs_and_sync.js",
        "tab_overview.js",
        "tab_accounts.js",
        "tab_portfolios.js",
        "tab_projections.js",
        "tab_settings.js",
    }
    for js_file in js_files:
        chk = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert chk.returncode == 0, f"JS syntax error in {js_file.relative_to(REPO_ROOT)}: {chk.stderr}"


def test_csv_preview_custom_column_mapper_atomic_rollback_and_zero_pii_prompt(tmp_db_path: Path):
    with TestClient(app) as client:
        acct_resp = client.post(
            "/api/accounts",
            json={
                "name": "Custom CSV Bank Checking",
                "account_type": "checking",
                "institution": "Mapper Test Bank",
            },
        )
        assert acct_resp.status_code == 200
        acct_id = acct_resp.json()["id"]

        custom_csv = (
            "Settlement Day,Counterparty Label,Outflow USD,Inflow USD,RefCode\n"
            "02/14/2026,City Water Utility,94.25,,REF-101\n"
            "02/15/2026,Consulting Client,,3250.00,REF-102\n"
        )

        unmapped_prev = client.post(
            "/api/transactions/preview-csv",
            json={"csv_text": custom_csv, "account_id": acct_id},
        )
        assert unmapped_prev.status_code == 200
        assert unmapped_prev.json()["valid"] is False
        assert unmapped_prev.json()["error_count"] >= 3

        custom_mapping = {
            "date_col": "Settlement Day",
            "payee_col": "Counterparty Label",
            "debit_col": "Outflow USD",
            "credit_col": "Inflow USD",
            "external_id_col": "RefCode",
        }
        mapped_prev = client.post(
            "/api/transactions/preview-csv",
            json={
                "csv_text": custom_csv,
                "account_id": acct_id,
                "column_mapping": custom_mapping,
            },
        )
        assert mapped_prev.status_code == 200
        prev_body = mapped_prev.json()
        assert prev_body["valid"] is True
        assert prev_body["valid_row_count"] == 2
        assert prev_body["line_errors"] == []
        assert prev_body["preview_rows"][0]["amount"] == pytest.approx(-94.25)
        assert prev_body["preview_rows"][1]["amount"] == pytest.approx(3250.00)

        imp_resp = client.post(
            "/api/transactions/import-file",
            data={
                "account_id": str(acct_id),
                "column_mapping_json": json.dumps(custom_mapping),
                "save_mapping": "true",
            },
            files={"file": ("statement.csv", custom_csv.encode("utf-8"), "text/csv")},
        )
        assert imp_resp.status_code == 200
        assert imp_resp.json()["imported_count"] == 2
        assert imp_resp.json()["deduplicated_count"] == 0

        saved_prev = client.post(
            "/api/transactions/preview-csv",
            json={"csv_text": custom_csv, "account_id": acct_id},
        )
        assert saved_prev.status_code == 200
        assert saved_prev.json()["valid"] is True
        assert saved_prev.json()["resolved_mapping"]["date_col"] == "Settlement Day"

        malformed_csv = (
            "Settlement Day,Counterparty Label,Outflow USD,Inflow USD,RefCode\n"
            "02/20/2026,Valid Grocer,61.10,,REF-201\n"
            "15/45/2026,Broken Date Row,20.00,,REF-202\n"
            "02/22/2026,Broken Amount Row,$not_a_number,,REF-203\n"
        )
        bad_imp = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={"file": ("broken.csv", malformed_csv.encode("utf-8"), "text/csv")},
        )
        assert bad_imp.status_code == 400
        bad_body = bad_imp.json()
        error_lines = [err["line_number"] for err in bad_body["line_errors"]]
        assert error_lines == [3, 4]
        assert "no real balances, names, or account numbers" in bad_body["zero_pii_ai_prompt"]

        txns_after = client.get(f"/api/transactions?account_id={acct_id}").json()["transactions"]
        assert len(txns_after) == 2, "Malformed CSV must roll back / abort atomically with 0 partial inserts!"

        empty_imp = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={"file": ("empty.csv", b"   \n  ", "text/csv")},
        )
        assert empty_imp.status_code == 400
        assert "empty" in empty_imp.json()["detail"].lower()

        header_only_imp = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={
                "file": (
                    "header_only.csv",
                    b"Settlement Day,Counterparty Label,Outflow USD,Inflow USD,RefCode\n",
                    "text/csv",
                )
            },
        )
        assert header_only_imp.status_code == 400
        assert header_only_imp.json()["line_errors"][0]["line_number"] == 2


def test_csv_multiline_line_numbers_explicit_unmap_and_invert_sign(tmp_db_path: Path):
    accts = list_accounts(db_path=tmp_db_path)
    acct_id = int(accts[0]["id"])

    multiline_csv = (
        "Date,Payee,Amount,Memo\n"
        '2026-10-01,Whole Foods,-84.50,"Line one of memo\nLine two of memo"\n'
        "2026-99-99,Broken Date Row,-19.00,Single line\n"
    )
    preview_ml = inspect_csv_headers_and_preview(csv_text=multiline_csv, account_id=acct_id, db_path=tmp_db_path)
    assert preview_ml["valid"] is False
    assert len(preview_ml["line_errors"]) == 1
    assert preview_ml["line_errors"][0]["line_number"] == 4
    assert "Line 4" in preview_ml["line_errors"][0]["message"]

    cc_csv_month1 = (
        "Date,Description,Type,Amount\n"
        "2026-10-03,Whole Foods Market,Sale,125.40\n"
        "2026-10-06,Card Statement Credit,Return,-35.00\n"
    )
    auto_preview = inspect_csv_headers_and_preview(csv_text=cc_csv_month1, account_id=acct_id, db_path=tmp_db_path)
    assert auto_preview["resolved_mapping"]["category_col"] == "Type"
    assert auto_preview["resolved_mapping"]["invert_sign"] == "false"

    explicit_map = {
        "date_col": "Date",
        "payee_col": "Description",
        "amount_col": "Amount",
        "debit_col": "",
        "credit_col": "",
        "category_col": "",
        "memo_col": "",
        "external_id_col": "",
        "invert_sign": "true",
    }
    mapped_preview = inspect_csv_headers_and_preview(
        csv_text=cc_csv_month1,
        account_id=acct_id,
        column_mapping=explicit_map,
        db_path=tmp_db_path,
    )
    assert mapped_preview["valid"] is True
    assert mapped_preview["resolved_mapping"]["category_col"] == ""
    assert mapped_preview["resolved_mapping"]["invert_sign"] == "true"
    assert mapped_preview["preview_rows"][0]["amount"] == pytest.approx(-125.40)
    assert mapped_preview["preview_rows"][0]["category"] == "groceries"
    assert mapped_preview["preview_rows"][1]["amount"] == pytest.approx(35.00)

    imp1 = import_csv_transactions(
        account_id=acct_id,
        csv_text=cc_csv_month1,
        column_mapping=explicit_map,
        save_mapping=True,
        db_path=tmp_db_path,
    )
    assert imp1["imported_count"] == 2

    cc_csv_month2 = "Date,Description,Type,Amount\n2026-11-02,Delta Airlines,Sale,410.00\n"
    saved_preview = inspect_csv_headers_and_preview(
        csv_text=cc_csv_month2,
        account_id=acct_id,
        column_mapping=None,
        db_path=tmp_db_path,
    )
    assert saved_preview["resolved_mapping"]["category_col"] == ""
    assert saved_preview["resolved_mapping"]["invert_sign"] == "true"
    assert saved_preview["preview_rows"][0]["amount"] == pytest.approx(-410.00)
    assert saved_preview["preview_rows"][0]["category"] == "travel"


def test_favicon_and_security_headers():
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert home.headers["X-Content-Type-Options"] == "nosniff"
        assert home.headers["X-Frame-Options"] == "DENY"
        assert "frame-ancestors 'none'" in home.headers["Content-Security-Policy"]

        fav = client.get("/favicon.ico")
        assert fav.status_code == 200
        assert "image/x-icon" in fav.headers.get("content-type", "")
        assert fav.content[:4] == b"\x00\x00\x01\x00"


def test_tsv_delimiter_auto_detection_quoted_commas_and_line_errors(tmp_db_path: Path):
    acct_id = int(list_accounts(db_path=tmp_db_path)[0]["id"])
    tsv_text = (
        "Date\tPayee\tAmount\tCategory\tMemo\n"
        "2026-10-01\tLaw Firm, LLP\t-450.00\tessential\tRetainer, Q4\n"
        "2026-10-05\tEmployer Payroll, Inc.\t6200.00\tincome\tDirect deposit\n"
    )
    prev = inspect_csv_headers_and_preview(csv_text=tsv_text, account_id=acct_id, db_path=tmp_db_path)
    assert prev["valid"] is True
    assert prev["detected_delimiter"] == "tab"
    assert prev["valid_row_count"] == 2
    assert prev["preview_rows"][0]["payee"] == "Law Firm, LLP"
    assert prev["preview_rows"][0]["amount"] == pytest.approx(-450.00)

    imp1 = import_csv_transactions(account_id=acct_id, csv_text=tsv_text, db_path=tmp_db_path)
    assert imp1["detected_delimiter"] == "tab"
    assert imp1["imported_count"] == 2
    assert imp1["deduplicated_count"] == 0

    imp2 = import_csv_transactions(account_id=acct_id, csv_text=tsv_text, db_path=tmp_db_path)
    assert imp2["imported_count"] == 0
    assert imp2["deduplicated_count"] == 2

    comma_with_quoted_tab = 'Date,Payee,Amount,"Memo\tNote"\n2026-10-08,Corner Cafe,-14.25,Coffee\n'
    prev_comma = inspect_csv_headers_and_preview(
        csv_text=comma_with_quoted_tab, account_id=acct_id, db_path=tmp_db_path
    )
    assert prev_comma["valid"] is True
    assert prev_comma["detected_delimiter"] == "comma"

    tsv_commas_in_headers = (
        "Date\tDescription, Payee, or Merchant\tAmount (USD, Signed)\n"
        "2026-10-09\tNeighborhood Bakery\t-18.75\n"
        "2026-10-10\tConsulting Retainer\t1500.00\n"
    )
    prev_tsv_hdr_commas = inspect_csv_headers_and_preview(
        csv_text=tsv_commas_in_headers,
        account_id=acct_id,
        column_mapping={
            "date_col": "Date",
            "payee_col": "Description, Payee, or Merchant",
            "amount_col": "Amount (USD, Signed)",
        },
        db_path=tmp_db_path,
    )
    assert prev_tsv_hdr_commas["detected_delimiter"] == "tab"
    assert prev_tsv_hdr_commas["headers"] == [
        "Date",
        "Description, Payee, or Merchant",
        "Amount (USD, Signed)",
    ]
    assert prev_tsv_hdr_commas["valid"] is True
    assert prev_tsv_hdr_commas["preview_rows"][0]["payee"] == "Neighborhood Bakery"
    assert prev_tsv_hdr_commas["preview_rows"][0]["amount"] == pytest.approx(-18.75)

    with TestClient(app) as client:
        xlsx_prev = client.post(
            "/api/transactions/preview-csv",
            json={"account_id": acct_id, "csv_text": "PK\x03\x04\x00\x00binary-xlsx-payload"},
        )
        assert xlsx_prev.status_code == 400
        assert "binary file detected" in xlsx_prev.json()["detail"].lower()

        nul_imp = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={"file": ("bad.csv", b"Date,Payee,Amount\n2026-10-11,Bad\x00Row,-9.99\n", "text/csv")},
        )
        assert nul_imp.status_code == 400

        huge_field_csv = "Date,Payee,Amount,Memo\n2026-10-11,Store,-12.00," + ("X" * 140_000) + "\n"
        huge_imp = client.post(
            "/api/transactions/import-file",
            data={"account_id": str(acct_id)},
            files={"file": ("huge.csv", huge_field_csv.encode("utf-8"), "text/csv")},
        )
        assert huge_imp.status_code == 400

    bad_tsv = "Date\tPayee\tAmount\n2026-10-01\tValid Row\t-20.00\n2026-10-02\tBad Row\tNOT_A_NUM\n"
    with pytest.raises(CSVValidationError) as exc_info:
        import_csv_transactions(account_id=acct_id, csv_text=bad_tsv, db_path=tmp_db_path)
    assert exc_info.value.line_errors[0]["line_number"] == 3


def test_multi_account_csv_tsv_auto_creation_transfer_linking_and_atomic_rollback(tmp_path: Path):
    fresh_db = tmp_path / "fresh_multi.db"
    init_database(db_path=fresh_db)
    assert list_accounts(db_path=fresh_db) == []

    conflicting_csv = (
        "Date,Account,Account_Type,Payee,Amount\n"
        "2026-10-01,Main Checking,checking,Opening Deposit,5000.00\n"
        "2026-10-02,Main Checking,roth,Conflicting Type Row,100.00\n"
    )
    with pytest.raises(CSVValidationError) as conflict_err:
        import_csv_transactions(account_id=None, csv_text=conflicting_csv, db_path=fresh_db)
    assert conflict_err.value.line_errors[0]["line_number"] == 3
    assert list_accounts(db_path=fresh_db) == []
    assert list_transactions(db_path=fresh_db) == []

    multi_csv = (
        "Date,Account,Account_Type,Action,Ticker,Shares,Price,Amount,Payee,Category\n"
        "2026-10-01,Main Operating Checking,checking,,,,,8000.00,Direct Deposit,income\n"
        "2026-10-03,Travel Visa,Visa,,,,,-320.00,Hotel Booking,travel\n"
        "2026-10-06,Main Operating Checking,checking,,,,,-320.00,Transfer to Travel Visa,transfer\n"
        "2026-10-06,Travel Visa,credit_card,,,,,320.00,Payment from Main Operating Checking,transfer\n"
        "2026-10-08,Vanguard Roth IRA,Roth IRA,Buy,VTI,20,250.00,-5000.00,Buy 20 VTI,investment\n"
        "2026-10-09,Individual Brokerage,Brokerage,Sell,VTI,5,255.00,1275.00,Sell 5 VTI,investment\n"
    )
    prev_multi = inspect_csv_headers_and_preview(csv_text=multi_csv, account_id=None, db_path=fresh_db)
    assert prev_multi["valid"] is True
    assert len(prev_multi["accounts_to_create"]) == 4
    assert len(prev_multi["warnings"]) == 1
    assert "Individual Brokerage — VTI ends at -5 shares" in prev_multi["warnings"][0]

    imp_multi = import_csv_transactions(account_id=None, csv_text=multi_csv, db_path=fresh_db)
    assert imp_multi["imported_count"] == 6
    assert len(imp_multi["accounts_created"]) == 4
    assert imp_multi["matched_transfers"] == 1

    ledgers = {a["name"]: a for a in compute_account_ledgers(db_path=fresh_db)["accounts"]}
    assert set(ledgers.keys()) == {
        "Main Operating Checking",
        "Travel Visa",
        "Vanguard Roth IRA",
        "Individual Brokerage",
    }
    assert ledgers["Main Operating Checking"]["account_type"] == "checking"
    assert ledgers["Main Operating Checking"]["cash_balance"] == pytest.approx(8000.00 - 320.00)
    assert ledgers["Travel Visa"]["account_type"] == "credit_card"
    assert ledgers["Travel Visa"]["cash_balance"] == pytest.approx(0.0)
    assert ledgers["Vanguard Roth IRA"]["account_type"] == "roth"
    assert ledgers["Individual Brokerage"]["account_type"] == "taxable"

    followup_csv = (
        "Date,Account,Payee,Amount,Category\n"
        "2026-10-15,main operating checking,Electric Utility,-110.00,utilities\n"
    )
    imp_followup = import_csv_transactions(account_id=None, csv_text=followup_csv, db_path=fresh_db)
    assert imp_followup["imported_count"] == 1
    assert imp_followup["accounts_created"] == []
    assert len(list_accounts(db_path=fresh_db)) == 4

    chk_id = int(ledgers["Main Operating Checking"]["id"])
    fidelity_like_csv = (
        "Date,Account,Account Type,Description,Amount\n"
        "2026-10-20,****9876,Premier Plus Checking,ATM Rebate,12.50\n"
    )
    imp_single = import_csv_transactions(account_id=chk_id, csv_text=fidelity_like_csv, db_path=fresh_db)
    assert imp_single["imported_count"] == 1
    assert imp_single["accounts_created"] == []
    assert len(list_accounts(db_path=fresh_db)) == 4
    ledgers_after_single = {a["name"]: a for a in compute_account_ledgers(db_path=fresh_db)["accounts"]}
    assert ledgers_after_single["Main Operating Checking"]["cash_balance"] == pytest.approx(
        8000.00 - 320.00 - 110.00 + 12.50
    )

    with TestClient(app) as client:
        ofx_resp = client.post(
            "/api/transactions/import-file",
            data={"account_id": "0"},
            files={"file": ("stmt.ofx", b"<OFX></OFX>", "application/x-ofx")},
        )
        assert ofx_resp.status_code == 400
        assert "Select a target account" in ofx_resp.json()["detail"]


def test_published_backup_json_spec_example_roundtrip(tmp_path: Path):
    spec_path = REPO_ROOT / "docs" / "BACKUP_JSON_SPEC.md"
    assert spec_path.exists()
    spec_md = spec_path.read_text(encoding="utf-8")
    json_blocks = re.findall(r"```json\s*(\{.*?\})\s*```", spec_md, flags=re.DOTALL)
    assert len(json_blocks) >= 2
    example_payload = json.loads(json_blocks[-1])
    assert example_payload["schema"] == "ebenezer_backup_v1"

    spec_db = tmp_path / "spec_roundtrip.db"
    counts = import_backup_dict(example_payload, db_path=spec_db)
    ensure_market_data_seeded(db_path=spec_db)
    assert counts["accounts"] == 3
    assert counts["transactions"] == 5
    assert counts["capex_items"] == 1

    ledgers = {a["name"]: a for a in compute_account_ledgers(db_path=spec_db)["accounts"]}
    assert ledgers["Primary Checking"]["cash_balance"] == pytest.approx(18500.0 - 185.40)
    assert ledgers["Rewards Card"]["cash_balance"] == pytest.approx(0.0)
    assert ledgers["Taxable Brokerage"]["positions"][0]["ticker"] == "VTI"
    assert ledgers["Taxable Brokerage"]["positions"][0]["shares"] == pytest.approx(120.0)

    for idx in range(5):
        create_account(name=f"Bump Acct {idx}", account_type="savings", db_path=spec_db)
    rev_before_restore = int(get_system_state(db_path=spec_db)["state_revision"])
    assert rev_before_restore >= 6

    older_backup_with_splits = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "user_profile": [{"id": 1, "age": 49, "trend_rule": "sma", "return_haircut": "-2%"}],
            "accounts": [{"id": 1, "name": "Split Checking", "account_type": "checking"}],
            "transactions": [
                {
                    "account_id": 1,
                    "posted_date": "2026-10-15",
                    "tx_type": "cash_out",
                    "payee": "Warehouse Club",
                    "amount": -60.0,
                    "category": "groceries",
                    "external_id": "RCPT-777",
                },
                {
                    "account_id": 1,
                    "posted_date": "2026-10-15",
                    "tx_type": "cash_out",
                    "payee": "Warehouse Club",
                    "amount": -60.0,
                    "category": "groceries",
                    "external_id": "RCPT-777",
                },
            ],
            "system_state": [
                {
                    "id": 1,
                    "state_revision": 2,
                    "last_mutation_type": "old_export",
                    "last_mutation_at": "2026-01-01T00:00:00Z",
                    "last_market_poll_at": "2026-01-01T00:00:00Z",
                    "last_projection_poll_at": "2026-01-01T00:00:00Z",
                }
            ],
        },
    }
    split_counts = import_backup_dict(older_backup_with_splits, db_path=spec_db)
    assert split_counts["transactions"] == 2
    rev_after_restore = int(get_system_state(db_path=spec_db)["state_revision"])
    assert rev_after_restore == rev_before_restore + 1
    restored_prof = get_user_profile(db_path=spec_db)
    assert restored_prof["trend_rule"] == "SMA"
    assert restored_prof["projection_dollars_mode"] == "real"

    with TestClient(app) as client:
        for bad_payload in (
            {
                "schema": "ebenezer_household_state_v1",
                "tables": {"accounts": [], "transactions": []},
            },
            {
                "schema": "ebenezer_backup_v1",
                "tables": {
                    "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
                    "transactions": [
                        {
                            "account_id": 999,
                            "posted_date": "2026-10-01",
                            "tx_type": "cash_out",
                            "payee": "Orphan FK",
                            "amount": -10.0,
                        }
                    ],
                },
            },
            {
                "schema": "ebenezer_backup_v1",
                "tables": {
                    "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
                    "transactions": [
                        {
                            "account_id": 1,
                            "posted_date": "2026-10-01",
                            "tx_type": "cash_out",
                            "payee": "Null Amt",
                            "amount": None,
                        }
                    ],
                },
            },
            {
                "schema": "ebenezer_backup_v1",
                "tables": {
                    "user_profile": [{"id": 1, "return_haircut": "-3%"}],
                    "accounts": [],
                    "transactions": [],
                },
            },
        ):
            bad_resp = client.post("/api/backup/import", json=bad_payload)
            assert bad_resp.status_code == 400


def test_backup_export_import_projection_dollars_mode_and_rejection(
    tmp_path: Path,
    tmp_db_path: Path,
):
    """Verifies backup export/import preserves `projection_dollars_mode` and rejects invalid/null values with HTTP 400 and zero DB mutation."""
    # 1. Export/import round-trip preserving "nominal"
    update_user_profile({"projection_dollars_mode": "nominal"}, db_path=tmp_db_path)
    exported = export_backup_dict(db_path=tmp_db_path)
    assert exported["tables"]["user_profile"][0]["projection_dollars_mode"] == "nominal"

    fresh_db = tmp_path / "restore_nominal.db"
    import_backup_dict(exported, db_path=fresh_db)
    assert get_user_profile(db_path=fresh_db)["projection_dollars_mode"] == "nominal"

    # 2. Invalid or explicit JSON null `projection_dollars_mode` fails with HTTP 400 and leaves DB untouched
    with TestClient(app) as client:
        before_prof = get_user_profile(db_path=tmp_db_path)
        before_accts = list_accounts(db_path=tmp_db_path)
        before_rev = int(get_system_state(db_path=tmp_db_path)["state_revision"])

        for bad_mode in ("future", "", True, None):
            bad_backup = {
                "schema": "ebenezer_backup_v1",
                "tables": {
                    "user_profile": [{"id": 1, "projection_dollars_mode": bad_mode}],
                    "accounts": [{"id": 99, "name": "Should Not Persist", "account_type": "checking"}],
                    "transactions": [],
                },
            }
            resp = client.post("/api/backup/import", json=bad_backup)
            assert resp.status_code == 400

        after_prof = get_user_profile(db_path=tmp_db_path)
        after_accts = list_accounts(db_path=tmp_db_path)
        after_rev = int(get_system_state(db_path=tmp_db_path)["state_revision"])
        assert after_prof["projection_dollars_mode"] == before_prof["projection_dollars_mode"] == "nominal"
        assert [a["id"] for a in after_accts] == [a["id"] for a in before_accts]
        assert after_rev == before_rev


def test_backup_export_import_guardrail_params_and_rejection(
    tmp_path: Path,
    tmp_db_path: Path,
):
    """Verifies backup export/import preserves guardrail params, defaults omitted legacy keys, and rejects invalid/null values atomically."""
    custom = {
        "swr_adjustment": 75.0,
        "change_cap_upper": 10.0,
        "change_cap_lower": 4.0,
        "withdrawal_floor": 85.0,
    }
    update_user_profile(custom, db_path=tmp_db_path)
    exported = export_backup_dict(db_path=tmp_db_path)
    for k, v in custom.items():
        assert exported["tables"]["user_profile"][0][k] == pytest.approx(v)

    fresh_db = tmp_path / "restore_guardrails.db"
    import_backup_dict(exported, db_path=fresh_db)
    restored_prof = get_user_profile(db_path=fresh_db)
    for k, v in custom.items():
        assert restored_prof[k] == pytest.approx(v)

    # Legacy backup omitting the 4 guardrail keys receives SQLite defaults (50.0, 5.0, 2.5, 90.0)
    legacy_backup = json.loads(json.dumps(exported))
    for k in custom:
        legacy_backup["tables"]["user_profile"][0].pop(k, None)
    legacy_restore_db = tmp_path / "restore_legacy_guardrails.db"
    import_backup_dict(legacy_backup, db_path=legacy_restore_db)
    legacy_prof = get_user_profile(db_path=legacy_restore_db)
    assert legacy_prof["swr_adjustment"] == pytest.approx(50.0)
    assert legacy_prof["change_cap_upper"] == pytest.approx(5.0)
    assert legacy_prof["change_cap_lower"] == pytest.approx(2.5)
    assert legacy_prof["withdrawal_floor"] == pytest.approx(90.0)

    # Invalid or explicit JSON null guardrail values fail with HTTP 400 and zero DB mutation
    field_bounds = {
        "swr_adjustment": (0.0, 200.0),
        "change_cap_upper": (0.0, 50.0),
        "change_cap_lower": (0.0, 50.0),
        "withdrawal_floor": (0.0, 100.0),
    }
    with TestClient(app) as client:
        before_prof = get_user_profile(db_path=tmp_db_path)
        before_accts = list_accounts(db_path=tmp_db_path)
        before_rev = int(get_system_state(db_path=tmp_db_path)["state_revision"])

        for col, (min_v, max_v) in field_bounds.items():
            for bad_val in (None, True, False, "", "abc", "50", min_v - 0.01, max_v + 0.01, "nan", "inf"):
                bad_backup = {
                    "schema": "ebenezer_backup_v1",
                    "tables": {
                        "user_profile": [{"id": 1, col: bad_val}],
                        "accounts": [{"id": 99, "name": "Should Not Persist", "account_type": "checking"}],
                        "transactions": [],
                    },
                }
                resp = client.post("/api/backup/import", json=bad_backup)
                assert resp.status_code == 400

            for bad_float in (float("nan"), float("inf"), float("-inf")):
                bad_float_backup = {
                    "schema": "ebenezer_backup_v1",
                    "tables": {
                        "user_profile": [{"id": 1, col: bad_float}],
                        "accounts": [{"id": 99, "name": "Should Not Persist", "account_type": "checking"}],
                        "transactions": [],
                    },
                }
                with pytest.raises(ValueError):
                    import_backup_dict(bad_float_backup, db_path=tmp_db_path)

        after_prof = get_user_profile(db_path=tmp_db_path)
        after_accts = list_accounts(db_path=tmp_db_path)
        after_rev = int(get_system_state(db_path=tmp_db_path)["state_revision"])
        for k, v in custom.items():
            assert after_prof[k] == before_prof[k] == pytest.approx(v)
        assert [a["id"] for a in after_accts] == [a["id"] for a in before_accts]
        assert after_rev == before_rev


def test_batch_csv_ofx_and_simplefin_imports_bump_state_revision_once(tmp_path: Path):
    """
    Verifies multi-row CSV (including auto-created accounts + saved mapping), OFX, and SimpleFIN
    batch imports each increment `system_state.state_revision` by exactly `+1` per batch (and `+0`
    on immediate 100%-deduplicated re-imports).
    """
    db_file = tmp_path / "batch_rev.db"
    init_database(db_path=db_file)
    checking = create_account(name="Main Checking", account_type="checking", db_path=db_file)
    aid = int(checking["id"])

    today = eastern_today()
    d1 = (today - timedelta(days=12)).isoformat()
    d2 = (today - timedelta(days=9)).isoformat()
    d3 = (today - timedelta(days=5)).isoformat()
    d4 = (today - timedelta(days=2)).isoformat()

    rev0 = int(get_system_state(db_path=db_file)["state_revision"])
    csv_text = "\n".join(
        [
            "Date,Payee,Amount,Category,Account",
            f"{d1},Payroll Direct Deposit,4200.00,income,Main Checking",
            f"{d2},Whole Foods Market,-142.50,groceries,Main Checking",
            f"{d3},High Yield Opening,1000.00,transfer,New Savings",
        ]
    )
    csv_res = import_csv_transactions(
        account_id=aid,
        csv_text=csv_text,
        column_mapping={"account_col": "Account"},
        save_mapping=True,
        db_path=db_file,
    )
    assert csv_res["imported_count"] == 3
    assert csv_res["accounts_created"] == ["New Savings"]
    rev1 = int(get_system_state(db_path=db_file)["state_revision"])
    assert rev1 == rev0 + 1

    # Immediate duplicate CSV re-import (without save_mapping) is a pure no-op (+0)
    dup_csv_res = import_csv_transactions(
        account_id=aid,
        csv_text=csv_text,
        column_mapping={"account_col": "Account"},
        db_path=db_file,
    )
    assert dup_csv_res["imported_count"] == 0
    assert dup_csv_res["deduplicated_count"] == 3
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev1

    # Multi-row OFX statement import increments state_revision by +1
    d1_ofx = d1.replace("-", "")
    d4_ofx = d4.replace("-", "")
    ofx_text = f"""
    <OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS>
      <BANKTRANLIST>
        <DTSTART>{d1_ofx}</DTSTART><DTEND>{d4_ofx}</DTEND>
        <STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{d1_ofx}<TRNAMT>-65.40<FITID>OFX-1<NAME>City Electric</STMTTRN>
        <STMTTRN><TRNTYPE>DEBIT<DTPOSTED>{d4_ofx}<TRNAMT>-28.15<FITID>OFX-2<NAME>Corner Bakery</STMTTRN>
      </BANKTRANLIST>
      <LEDGERBAL><BALAMT>3963.95<DTASOF>{d4_ofx}</LEDGERBAL>
    </STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>
    """
    ofx_res = import_ofx_transactions(account_id=aid, ofx_text=ofx_text, db_path=db_file)
    assert ofx_res["imported_count"] == 2
    rev2 = int(get_system_state(db_path=db_file)["state_revision"])
    assert rev2 == rev1 + 1

    dup_ofx_res = import_ofx_transactions(account_id=aid, ofx_text=ofx_text, db_path=db_file)
    assert dup_ofx_res["imported_count"] == 0
    assert int(get_system_state(db_path=db_file)["state_revision"]) == rev2

    # Multi-row SimpleFIN sync increments state_revision by +1
    update_user_profile({"enable_simplefin": True}, db_path=db_file)
    rev2_after_sfin_opt_in = int(get_system_state(db_path=db_file)["state_revision"])
    sfin_payload = {
        "accounts": [
            {
                "transactions": [
                    {"id": "sf-1", "posted": d2, "amount": -19.99, "description": "Cloud Backup"},
                    {"id": "sf-2", "posted": d3, "amount": -84.00, "description": "Water Utility"},
                ]
            }
        ]
    }
    sfin_res = sync_simplefin_transactions(account_id=aid, mock_payload=sfin_payload, db_path=db_file)
    assert sfin_res["imported_count"] == 2
    rev3 = int(get_system_state(db_path=db_file)["state_revision"])
    assert rev3 == rev2_after_sfin_opt_in + 1


def test_legal_pages_renderer_endpoints_runtime_config_and_zero_jargon():
    from ebenezer.legal_pages import (
        LEGAL_PAGE_SLUGS,
        get_legal_page,
        list_legal_pages,
        list_legal_pages_with_html,
        render_legal_markdown_to_html,
    )

    assert LEGAL_PAGE_SLUGS == ("about", "privacy", "terms", "disclaimer")
    summary = list_legal_pages()
    assert [p["slug"] for p in summary] == ["about", "privacy", "terms", "disclaimer"]

    pages_map = list_legal_pages_with_html()
    assert set(pages_map.keys()) == {"about", "privacy", "terms", "disclaimer"}

    banned_tokens = (
        "regime",
        "research-grade",
        "deep-dive",
        "real-time",
        "arbitrage",
        "simple moving average",
        "telemetry",
        "lumpy",
        "statutory",
        "decumulation",
        "waterfall",
        "capex",
    )
    for slug, page in pages_map.items():
        raw_md = page["body_markdown"]
        body_html = page["body_html"]
        assert len(raw_md) > 400
        assert "<h2 id=" in body_html
        assert "Ebenezer Money LLC" in body_html
        assert "support@ebenezermoney.com" in body_html
        lowered = (raw_md + "\n" + body_html).lower()
        for bad in banned_tokens:
            assert bad not in lowered, f"Forbidden token {bad!r} found in legal page {slug!r}"

    # Specific required attributions and founder metadata
    about_html = pages_map["about"]["body_html"]
    assert (
        '<a href="https://www.linkedin.com/in/paulfdunn/" target="_blank" rel="noopener noreferrer">Paul Dunn</a>'
        in about_html
    )
    assert "Hewlett Packard Enterprise" in about_html
    assert "Zendesk" in about_html

    privacy_html = pages_map["privacy"]["body_html"]
    assert "~/Library/Application Support/Ebenezer Money/files/*.db" in privacy_html
    assert "%LOCALAPPDATA%\\Ebenezer Money\\files\\*.db" in privacy_html
    assert "~/.ebenezer/files/*.db" in privacy_html
    assert "SimpleFIN" in privacy_html
    assert "ebenezer_backup_v1" in privacy_html

    terms_html = pages_map["terms"]["body_html"]
    assert "~/Library/Application Support/Ebenezer Money/files/*.db" in terms_html
    assert "%LOCALAPPDATA%\\Ebenezer Money\\files\\*.db" in terms_html
    assert "~/.ebenezer/files/*.db" in terms_html
    assert "FSL-1.1-ALv2" in terms_html
    assert "Permitted Purpose" in terms_html
    assert "Apache License, Version 2.0" in terms_html

    disclaimer_html = pages_map["disclaimer"]["body_html"]
    assert "zero runtime FRED® API requests" in disclaimer_html
    assert (
        "This product is not endorsed or certified by the Federal Reserve Bank of St. Louis"
        in disclaimer_html
    )

    # Unsafe schemes (`javascript:`) must never render as `<a href=...>`
    unsafe_rendered = render_legal_markdown_to_html(
        "Check [bad](javascript:alert(1)) and <script>alert(1)</script>."
    )
    assert "<script>" not in unsafe_rendered
    assert 'href="javascript:' not in unsafe_rendered

    with pytest.raises(KeyError):
        get_legal_page("unknown")

    with TestClient(app) as client:
        r_list = client.get("/api/legal")
        assert r_list.status_code == 200
        assert [p["slug"] for p in r_list.json()["pages"]] == [
            "about",
            "privacy",
            "terms",
            "disclaimer",
        ]

        for slug in ("about", "privacy", "terms", "disclaimer"):
            r_page = client.get(f"/api/legal/{slug}")
            assert r_page.status_code == 200
            payload = r_page.json()
            assert payload["slug"] == slug
            assert payload["body_html"] == pages_map[slug]["body_html"]

        for bad_slug in ("nonexistent", "../LICENSE", "..%2FLICENSE", "about/extra"):
            r_404 = client.get(f"/api/legal/{bad_slug}")
            assert r_404.status_code == 404

        rt = client.get("/api/runtime-config").json()
        assert "legal_pages" in rt
        assert set(rt["legal_pages"].keys()) == {"about", "privacy", "terms", "disclaimer"}


def test_backup_and_merge_enforce_split_conservation_and_parent_invariants(
    tmp_path: Path,
    empty_db_path: Path,
) -> None:
    """
    P0-06 Regression: Verifies `import_backup_dict` (both `replace` and `merge`) enforces
    `_validate_and_normalize_splits` cent-exact conservation, split parent eligibility,
    orphan-split rejection, unmapped split `transfer_account_id` rejection, and duplicate-skip
    safety on valid merged split entries.
    """
    chk = create_account("Baseline Checking", "checking", db_path=empty_db_path)
    create_transaction(
        account_id=chk["id"],
        posted_date="2026-01-05",
        payee="Baseline Grocery",
        amount=-50.0,
        category="groceries",
        db_path=empty_db_path,
    )
    rev_before = int(get_system_state(db_path=empty_db_path)["state_revision"])

    def _base_valid_backup() -> dict:
        return {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [
                    {"id": 1, "name": "Import Checking", "account_type": "checking"},
                    {"id": 2, "name": "Import Savings", "account_type": "savings"},
                    {"id": 3, "name": "Import Brokerage", "account_type": "taxable"},
                ],
                "transactions": [
                    {
                        "id": 10,
                        "account_id": 1,
                        "posted_date": "2026-02-01",
                        "tx_type": "cash_out",
                        "payee": "Split Vendor",
                        "amount": -100.0,
                        "category": "split",
                        "ticker": "",
                        "shares_delta": 0.0,
                        "is_split": 1,
                    }
                ],
                "transaction_splits": [
                    {"transaction_id": 10, "split_order": 0, "amount": -60.0, "category": "groceries"},
                    {"transaction_id": 10, "split_order": 1, "amount": -40.0, "category": "dining"},
                ],
            },
        }

    invalid_cases = []

    # 1. < 2 split lines
    b1 = _base_valid_backup()
    b1["tables"]["transaction_splits"] = [
        {"transaction_id": 10, "split_order": 0, "amount": -100.0, "category": "groceries"}
    ]
    invalid_cases.append(("lt_2_splits", b1))

    # 2. $0.00 split line
    b2 = _base_valid_backup()
    b2["tables"]["transaction_splits"] = [
        {"transaction_id": 10, "split_order": 0, "amount": -100.0, "category": "groceries"},
        {"transaction_id": 10, "split_order": 1, "amount": 0.0, "category": "dining"},
    ]
    invalid_cases.append(("zero_split_line", b2))

    # 3. Sum mismatch
    b3 = _base_valid_backup()
    b3["tables"]["transaction_splits"][1]["amount"] = -39.99
    invalid_cases.append(("sum_mismatch", b3))

    # 4. Split line category='split'
    b4 = _base_valid_backup()
    b4["tables"]["transaction_splits"][0]["category"] = "split"
    invalid_cases.append(("split_line_cat_split", b4))

    # 5. Self transfer_account_id on split line
    b5 = _base_valid_backup()
    b5["tables"]["transaction_splits"][1]["category"] = "transfer"
    b5["tables"]["transaction_splits"][1]["transfer_account_id"] = 1
    invalid_cases.append(("self_transfer_split", b5))

    # 6. Boolean amount / transfer_account_id
    b6 = _base_valid_backup()
    b6["tables"]["transaction_splits"][0]["amount"] = True
    invalid_cases.append(("bool_split_amount", b6))

    # 7. Security trade parent (buy / ticker / shares_delta)
    b7 = _base_valid_backup()
    b7["tables"]["transactions"][0].update({"tx_type": "buy", "ticker": "VTI", "shares_delta": 1.0})
    invalid_cases.append(("security_parent", b7))

    # 8. opening_cash / balance_adjustment / transfer parent
    for bad_type in ("opening_cash", "balance_adjustment", "transfer"):
        b8 = _base_valid_backup()
        b8["tables"]["transactions"][0]["tx_type"] = bad_type
        invalid_cases.append((f"bad_parent_type_{bad_type}", b8))

    # 9. Parent with transfer_account_id is not None
    b9 = _base_valid_backup()
    b9["tables"]["transactions"][0]["transfer_account_id"] = 2
    invalid_cases.append(("parent_has_transfer_acct", b9))

    # 10. Parent with category != 'split'
    b10 = _base_valid_backup()
    b10["tables"]["transactions"][0]["category"] = "groceries"
    invalid_cases.append(("parent_bad_category", b10))

    # 11. is_split == 1 with 0 splits (missing splits)
    b11 = _base_valid_backup()
    b11["tables"]["transaction_splits"] = []
    invalid_cases.append(("missing_splits", b11))

    # 12. is_split == 0 with attached splits
    b12 = _base_valid_backup()
    b12["tables"]["transactions"][0]["is_split"] = 0
    invalid_cases.append(("is_split_0_with_splits", b12))

    # 13. Orphan split referencing non-existent transaction_id
    b13 = _base_valid_backup()
    b13["tables"]["transaction_splits"].append(
        {"transaction_id": 999, "split_order": 2, "amount": -10.0, "category": "dining"}
    )
    invalid_cases.append(("orphan_split", b13))

    with TestClient(app) as client:
        for label, bad_payload in invalid_cases:
            for mode in ("replace", "merge"):
                with pytest.raises(ValueError):
                    import_backup_dict(bad_payload, import_mode=mode, db_path=empty_db_path)
            resp = client.post("/api/backup/import", json=bad_payload)
            assert resp.status_code == 400, f"Expected HTTP 400 for {label}, got {resp.status_code}"

    # Verify zero partial DB mutation across all rejected replace/merge attempts
    assert [a["name"] for a in list_accounts(db_path=empty_db_path)] == ["Baseline Checking"]
    assert len(list_transactions(db_path=empty_db_path)) == 1
    assert int(get_system_state(db_path=empty_db_path)["state_revision"]) == rev_before

    # Unmapped split transfer_account_id in merge mode must raise ValueError (never silent None)
    unmapped_merge = _base_valid_backup()
    unmapped_merge["tables"]["transaction_splits"][1].update(
        {"category": "transfer", "transfer_account_id": 9999}
    )
    with pytest.raises(ValueError, match="unmapped transfer_account_id=9999"):
        import_backup_dict(unmapped_merge, import_mode="merge", db_path=empty_db_path)

    # Selective import with bogus deselected split transfer_account_id=99999 must NOT mask as unselected_account
    sel_bad = _base_valid_backup()
    sel_bad["tables"]["transaction_splits"][1].update(
        {"category": "transfer", "transfer_account_id": 99999}
    )
    with pytest.raises(ValueError, match="99999"):
        import_backup_dict(
            sel_bad,
            selected_account_ids=["1"],
            db_path=tmp_path / "sel_bad_split.db",
        )

    # Valid merge followed by duplicate merge (skipping is_split == 1 parent) succeeds with 0 orphan errors
    merge_db = tmp_path / "p0_06_valid_merge.db"
    init_database(db_path=merge_db)
    valid_b = _base_valid_backup()
    m1 = import_backup_dict(valid_b, import_mode="merge", db_path=merge_db)
    assert m1["transactions"] == 1
    assert m1["transaction_splits"] == 2
    m2 = import_backup_dict(valid_b, import_mode="merge", db_path=merge_db)
    assert m2["skipped_duplicates"] == 1
    assert m2["transactions"] == 0
    assert m2["transaction_splits"] == 0


def test_merge_mixed_explicit_and_omitted_transaction_ids_without_collision(
    tmp_path: Path,
) -> None:
    """
    M4 Challenger Defect 2 Regression: Verifies `_merge_backup_tables_into_conn` keeps omitted
    transaction `id` (`None`) in a disjoint synthetic namespace so mixing explicit `id=2`
    (`is_split=1`) at row 0 and `id=None` (`is_split=0`) at row 1 never collides, while
    duplicate explicit transaction IDs raise `ValueError`.
    """
    db_path = tmp_path / "m4_mixed_ids.db"
    init_database(db_path=db_path)

    mixed_backup = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
            "transactions": [
                {
                    "id": 2,
                    "account_id": 1,
                    "posted_date": "2026-02-01",
                    "tx_type": "cash_out",
                    "payee": "Split Market",
                    "amount": -100.0,
                    "category": "split",
                    "is_split": 1,
                },
                {
                    "id": None,
                    "account_id": 1,
                    "posted_date": "2026-02-02",
                    "tx_type": "cash_out",
                    "payee": "Corner Cafe",
                    "amount": -18.50,
                    "category": "dining",
                    "is_split": 0,
                },
            ],
            "transaction_splits": [
                {"transaction_id": 2, "split_order": 0, "amount": -60.0, "category": "groceries"},
                {"transaction_id": 2, "split_order": 1, "amount": -40.0, "category": "dining"},
            ],
        },
    }
    res = import_backup_dict(mixed_backup, import_mode="merge", db_path=db_path)
    assert res["transactions"] == 2
    assert res["transaction_splits"] == 2

    txs = {t["payee"]: t for t in list_transactions(db_path=db_path)}
    assert txs["Split Market"]["is_split"] is True
    assert len(txs["Split Market"]["splits"]) == 2
    assert txs["Corner Cafe"]["is_split"] is False

    # Re-merging the same mixed-ID backup deduplicates both rows cleanly
    res2 = import_backup_dict(mixed_backup, import_mode="merge", db_path=db_path)
    assert res2["skipped_duplicates"] == 2
    assert res2["transactions"] == 0

    # Duplicate explicit transaction IDs in merge must raise ValueError
    dup_id_backup = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
            "transactions": [
                {
                    "id": 5,
                    "account_id": 1,
                    "posted_date": "2026-02-05",
                    "tx_type": "cash_out",
                    "payee": "Row A",
                    "amount": -10.0,
                    "category": "dining",
                },
                {
                    "id": 5,
                    "account_id": 1,
                    "posted_date": "2026-02-06",
                    "tx_type": "cash_out",
                    "payee": "Row B",
                    "amount": -12.0,
                    "category": "dining",
                },
            ],
        },
    }
    with pytest.raises(ValueError, match="Duplicate transaction id=5"):
        import_backup_dict(dup_id_backup, import_mode="merge", db_path=db_path)


def test_import_backup_rejects_bool_in_inline_splits_and_selective_mode(
    tmp_path: Path,
) -> None:
    """
    M4 Challenger Defect 3 Regression: Verifies `bool` (`True`/`False`) values are rejected
    with `ValueError` across inline splits (`tx.id`, `sp.split_order`), selective import
    (`tx.account_id`, `sp.transaction_id`, `transfer_account_id`), non-selective `replace`
    (`tx.account_id`), and `merge` (`sp.split_order`).
    """
    # 1. Inline splits: tx["id"] as bool
    for bad_bool in (True, False):
        inline_bad_tid = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
                "transactions": [
                    {
                        "id": bad_bool,
                        "account_id": 1,
                        "posted_date": "2026-02-01",
                        "tx_type": "cash_out",
                        "payee": "Inline Split",
                        "amount": -10.0,
                        "splits": [
                            {"amount": -6.0, "category": "dining"},
                            {"amount": -4.0, "category": "groceries"},
                        ],
                    }
                ],
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(inline_bad_tid, db_path=tmp_path / f"inline_tid_{bad_bool}.db")

    # 2. Inline splits: sp["split_order"] as bool
    for bad_bool in (True, False):
        inline_bad_order = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
                "transactions": [
                    {
                        "id": 1,
                        "account_id": 1,
                        "posted_date": "2026-02-01",
                        "tx_type": "cash_out",
                        "payee": "Inline Split",
                        "amount": -10.0,
                        "splits": [
                            {"split_order": bad_bool, "amount": -6.0, "category": "dining"},
                            {"split_order": 1, "amount": -4.0, "category": "groceries"},
                        ],
                    }
                ],
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(inline_bad_order, db_path=tmp_path / f"inline_ord_{bad_bool}.db")

    # 3. Selective mode: tx["account_id"] as bool
    for bad_bool in (True, False):
        sel_bad_aid = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
                "transactions": [
                    {
                        "id": 1,
                        "account_id": bad_bool,
                        "posted_date": "2026-02-01",
                        "tx_type": "cash_out",
                        "payee": "Selective Bool Aid",
                        "amount": -10.0,
                        "category": "dining",
                    }
                ],
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(
                sel_bad_aid,
                selected_account_ids=["1"],
                db_path=tmp_path / f"sel_aid_{bad_bool}.db",
            )

    # 4. Selective mode: sp["transaction_id"] as bool (must raise ValueError, never silently skip)
    for bad_bool in (True, False):
        sel_bad_sp_tid = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
                "transactions": [
                    {
                        "id": 1,
                        "account_id": 1,
                        "posted_date": "2026-02-01",
                        "tx_type": "cash_out",
                        "payee": "Selective Split",
                        "amount": -10.0,
                        "category": "split",
                        "is_split": 1,
                    }
                ],
                "transaction_splits": [
                    {"transaction_id": bad_bool, "split_order": 0, "amount": -5.0, "category": "dining"},
                    {"transaction_id": 1, "split_order": 1, "amount": -5.0, "category": "groceries"},
                ],
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(
                sel_bad_sp_tid,
                selected_account_ids=["1"],
                db_path=tmp_path / f"sel_sp_tid_{bad_bool}.db",
            )

    # 5. Non-selective replace mode: tx["account_id"] as bool & merge mode: sp["split_order"] as bool
    rep_bad_aid = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
            "transactions": [
                {
                    "id": 1,
                    "account_id": True,
                    "posted_date": "2026-02-01",
                    "tx_type": "cash_out",
                    "payee": "Replace Bool Aid",
                    "amount": -10.0,
                    "category": "dining",
                }
            ],
        },
    }
    with pytest.raises(ValueError):
        import_backup_dict(rep_bad_aid, db_path=tmp_path / "rep_bad_aid.db")

    merge_bad_order = {
        "schema": "ebenezer_backup_v1",
        "tables": {
            "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
            "transactions": [
                {
                    "id": 1,
                    "account_id": 1,
                    "posted_date": "2026-02-01",
                    "tx_type": "cash_out",
                    "payee": "Merge Split",
                    "amount": -10.0,
                    "category": "split",
                    "is_split": 1,
                }
            ],
            "transaction_splits": [
                {"transaction_id": 1, "split_order": True, "amount": -5.0, "category": "dining"},
                {"transaction_id": 1, "split_order": 1, "amount": -5.0, "category": "groceries"},
            ],
        },
    }
    with pytest.raises(ValueError):
        import_backup_dict(merge_bad_order, import_mode="merge", db_path=tmp_path / "merge_bad_ord.db")


def test_backup_and_merge_reject_non_finite_and_bool_apy_yield_and_annual_max(
    tmp_path: Path,
) -> None:
    """M4 residual: `replace` and `merge` must reject bool/NaN/Inf/string on `apy_yield` and `annual_max_dollars`."""
    for bad_val in (True, False, float("nan"), float("inf"), float("-inf"), "bad"):
        rep_bad_apy = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [
                    {
                        "id": 1,
                        "name": "Checking",
                        "account_type": "checking",
                        "apy_yield": bad_val,
                    }
                ]
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(rep_bad_apy, db_path=tmp_path / f"rep_apy_{type(bad_val).__name__}.db")

    for bad_max in (True, False, float("nan"), float("inf"), float("-inf"), -10.0, "bad"):
        rep_bad_max = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
                "category_rules": [
                    {
                        "category_key": "dining",
                        "display_name": "Dining",
                        "flow_group": "discretionary",
                        "annual_max_dollars": bad_max,
                    }
                ],
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(rep_bad_max, db_path=tmp_path / f"rep_max_{type(bad_max).__name__}.db")

        merge_db = tmp_path / f"merge_max_{type(bad_max).__name__}.db"
        init_database(db_path=merge_db)
        merge_bad_max = {
            "schema": "ebenezer_backup_v1",
            "tables": {
                "accounts": [{"id": 1, "name": "Checking", "account_type": "checking"}],
                "category_rules": [
                    {
                        "category_key": "custom_coffee_cap",
                        "display_name": "Coffee Cap",
                        "flow_group": "discretionary",
                        "annual_max_dollars": bad_max,
                    }
                ],
            },
        }
        with pytest.raises(ValueError):
            import_backup_dict(merge_bad_max, import_mode="merge", db_path=merge_db)




