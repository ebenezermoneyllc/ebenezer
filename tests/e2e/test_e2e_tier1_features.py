"""
Tier 1 Opaque-Box Feature Coverage Suite (75 Test Cases: 5 per Feature F1-F15).
Maps 1:1 to T1-F01-01 .. T1-F15-05 in `e2e_spec_miner_1/handoff.md` and `TEST_INFRA.md`.
"""

import json
from pathlib import Path
import re
from typing import List

import pytest

from ebenezer.capex_engine import calculate_normalized_run_rate
from ebenezer.config import APP_TABS, CANONICAL_WIDGET_ROSTER
from ebenezer.database import (
    compute_portfolio_buckets,
    compute_register_cash_flow_telemetry,
    get_db_connection,
    list_capex_items,
)
from ebenezer.finance.core import (
    calculate_annualized_volatility,
    calculate_cagr,
    calculate_max_drawdown,
    calculate_time_in_market,
)
from ebenezer.guides_loader import list_guides
from tests.e2e._cdp_helper import DESKTOP_VIEWPORT, MOBILE_VIEWPORT, CdpBrowser
from tests.e2e._helpers import (
    REPO_ROOT,
    api_json,
    assert_age_free_stage_titles,
    click_add_account_button,
    compute_calendar_years,
    months_ago_iso,
    relative_date,
    scan_js_for_raw_hex_colors,
    seed_latest_bar_signal_flip,
)

REQUIRED_VIZ_KEYS = (
    "semantic",
    "tax_buckets",
    "asset_classes",
    "cash_flow",
    "strategy_slots",
    "wealth_cone",
    "charts",
)


# ---------------------------------------------------------------------------
# F1: Visual Token System (viz_config.py + :root + JS zero-hex)
# ---------------------------------------------------------------------------


def test_t1_f01_01_viz_config_and_runtime_config_endpoints(e2e_empty_client, e2e_load_sample):
    """T1-F01-01: GET /api/viz-config & /api/runtime-config expose all 7 canonical token groups."""
    e2e_load_sample("demo")
    r_viz = e2e_empty_client.get("/api/viz-config")
    r_rt = e2e_empty_client.get("/api/runtime-config")
    assert r_viz.status_code == 200
    assert r_rt.status_code == 200
    viz = r_viz.json()
    rt = r_rt.json()
    for key in REQUIRED_VIZ_KEYS:
        assert key in viz, f"Missing viz_config key '{key}'"
    assert rt.get("viz_config") == viz


@pytest.mark.gui
def test_t1_f01_02_root_css_custom_properties_injected(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F01-02: <style id='eb-viz-tokens'> injects :root --eb-* and semantic aliases matching /api/viz-config."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    status, viz = api_json(e2e_live_server.base_url, "GET", "/api/viz-config")
    assert status == 200

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    dom_info = cdp_browser.eval_js(
        """(() => {
            const styleEl = document.head.querySelector('style#eb-viz-tokens');
            const cs = getComputedStyle(document.documentElement);
            const propNames = [];
            for (const sheet of document.styleSheets) {
                if (sheet.ownerNode === styleEl) {
                    for (const rule of sheet.cssRules) {
                        for (const p of rule.style) {
                            if (p.startsWith('--eb-')) propNames.push(p);
                        }
                    }
                }
            }
            return {
                hasStyleEl: Boolean(styleEl),
                wcCount: propNames.length,
                bgPage: cs.getPropertyValue('--bg-page').trim(),
                surface: cs.getPropertyValue('--surface').trim(),
                accent: cs.getPropertyValue('--accent').trim(),
            };
        })()"""
    )
    assert dom_info["hasStyleEl"] is True
    assert dom_info["wcCount"] >= 10
    assert dom_info["bgPage"]
    assert dom_info["surface"]
    assert dom_info["accent"].lower() == viz["semantic"]["accent"].lower()


@pytest.mark.gui
def test_t1_f01_03_window_ebenezer_viz_config_matches_api(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F01-03: <script id='ebenezer-viz-config'> parses cleanly into window.EBENEZER_VIZ_CONFIG."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    status, api_viz = api_json(e2e_live_server.base_url, "GET", "/api/viz-config")
    assert status == 200

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    page_viz = cdp_browser.eval_js(
        """(() => {
            const el = document.getElementById('ebenezer-viz-config');
            if (!el || el.type !== 'application/json') return null;
            return {
                parsedTag: JSON.parse(el.textContent),
                globalObj: window.EBENEZER_VIZ_CONFIG || null,
            };
        })()"""
    )
    assert page_viz is not None
    assert page_viz["parsedTag"] == api_viz
    assert page_viz["globalObj"] == api_viz


def test_t1_f01_04_zero_raw_hex_color_literals_in_js():
    """T1-F01-04: Zero ad-hoc raw hex color literals exist in ebenezer/static/js/**/*.js."""
    js_dir = REPO_ROOT / "ebenezer" / "static" / "js"
    js_files = sorted(p for p in js_dir.rglob("*.js") if "vendor" not in p.parts)
    assert len(js_files) >= 20, f"Expected >= 20 modular JS files in {js_dir}, found {[str(p.relative_to(js_dir)) for p in js_files]}"
    violations = scan_js_for_raw_hex_colors(js_dir)
    assert violations == [], f"Raw hex color literals found in JS: {violations}"


def test_t1_f01_05_palette_uniqueness_and_valid_hex(e2e_empty_client):
    """T1-F01-05: Every color inside tax_buckets, asset_classes, and strategy_slots is distinct valid #RRGGBB."""
    viz = e2e_empty_client.get("/api/viz-config").json()
    hex_pat = re.compile(r"^#[0-9a-fA-F]{6}$")
    for group in ("tax_buckets", "asset_classes", "strategy_slots"):
        palette = viz[group]
        assert isinstance(palette, (dict, list)) and len(palette) >= 3
        vals = list(palette.values()) if isinstance(palette, dict) else list(palette)
        colors: List[str] = []
        for v in vals:
            if isinstance(v, str) and v.startswith("#"):
                assert hex_pat.match(v), f"{group} invalid hex color: {v}"
                colors.append(v.lower())
        assert len(colors) >= 3
        assert len(colors) == len(set(colors)), f"Duplicate colors in {group}: {colors}"


# ---------------------------------------------------------------------------
# F2: visual_guidelines Skill & AGENTS.md Route
# ---------------------------------------------------------------------------


def test_t1_f02_02_agents_md_under_20kb_cap():
    """T1-F02-02: .agents/AGENTS.md UTF-8 byte size is <= 20,000 bytes."""
    agents_path = REPO_ROOT / ".agents" / "AGENTS.md"
    size_bytes = len(agents_path.read_bytes())
    assert size_bytes <= 20_000, f".agents/AGENTS.md is {size_bytes} bytes (limit 20,000)"


def test_t1_f02_03_agents_md_routes_to_visual_guidelines():
    """T1-F02-03: .agents/AGENTS.md routes to .agents/skills/visual_guidelines/SKILL.md."""
    agents_text = (REPO_ROOT / ".agents" / "AGENTS.md").read_text(encoding="utf-8")
    assert "visual_guidelines/SKILL.md" in agents_text
    assert (REPO_ROOT / ".agents" / "skills" / "visual_guidelines" / "SKILL.md").is_file()


def test_t1_f02_05_visual_guidelines_documents_all_viz_token_groups():
    """T1-F02-05: visual_guidelines/SKILL.md documents every top-level token group exported by viz_config."""
    from ebenezer.viz_config import build_viz_config_payload

    text = (REPO_ROOT / ".agents" / "skills" / "visual_guidelines" / "SKILL.md").read_text(encoding="utf-8")
    low = text.lower()
    canonical_const_map = {
        "semantic": "SEMANTIC_TOKENS",
        "tax_buckets": "TAX_BUCKET_TOKENS",
        "asset_classes": "ASSET_CLASS_TOKENS",
        "cash_flow": "CASH_FLOW_TOKENS",
        "strategy_slots": "STRATEGY_SLOT_TOKENS",
        "wealth_cone": "CONE_TOKENS",
        "charts": "CHART_DEFAULTS",
    }
    payload = build_viz_config_payload()
    for group in payload.keys():
        const_name = canonical_const_map.get(group, group)
        assert group.lower() in low or const_name.lower() in low, (
            f"Token group '{group}' ({const_name}) missing from visual_guidelines/SKILL.md"
        )


# ---------------------------------------------------------------------------
# F3: Core CSS Form Width, ISO Date Wrapping, Popover & Accordion CSS
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t1_f03_04_wc_accordion_expand_collapse_zero_overflow(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F03-04: <details class='eb-accordion'> expands/collapses cleanly with 0px horizontal overflow."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    for vp in (DESKTOP_VIEWPORT, MOBILE_VIEWPORT):
        cdp_browser.set_viewport(vp)
        cdp_browser.goto("/")
        cdp_browser.navigate_tab("projections")
        accordions = cdp_browser.eval_js(
            """Array.from(document.querySelectorAll('details.eb-accordion')).map((d, i) => {
                if (!d.id) d.setAttribute('data-e2e-acc', String(i));
                return d.id ? '#' + d.id : `details.eb-accordion[data-e2e-acc="${i}"]`;
            })"""
        )
        assert len(accordions) >= 2, f"Expected >= 2 details.eb-accordion on Projections, got {accordions}"
        cdp_browser.verify_accordion_toggle(accordions[0])


# ---------------------------------------------------------------------------
# F4: Tab Rename (Portfolio -> Portfolios), #portfolio Redirect & Guides Sync
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t1_f04_01_app_tabs_portfolios_rename(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F04-01: APP_TABS and tab bar label render 'Portfolios' (never singular 'Portfolio')."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    status, dash = api_json(e2e_live_server.base_url, "GET", "/api/dashboard")
    assert status == 200
    tab_map = {t["tab_id"]: t["label"] for t in dash["app_tabs"]}
    assert tab_map.get("portfolios") == "Portfolios"
    assert "portfolio" not in tab_map

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    tab_labels = cdp_browser.eval_js(
        "Array.from(document.querySelectorAll('[role=\"tab\"]')).map(b => b.textContent.trim())"
    )
    assert "Portfolios" in tab_labels
    assert "Portfolio" not in tab_labels


@pytest.mark.gui
def test_t1_f04_04_guides_portfolios_tab_links_work(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F04-04: Zero guides use singular 'portfolio'; catalog card labels 'Portfolios' and reader opens cleanly."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    status, guides_payload = api_json(e2e_live_server.base_url, "GET", "/api/guides")
    assert status == 200
    guides = guides_payload["guides"]
    assert all(g["related_tab"] != "portfolio" for g in guides)
    port_guide = next((g for g in guides if g["related_tab"] == "portfolios"), None)
    assert port_guide is not None, "Expected at least one guide with related_tab == 'portfolios'"

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    cdp_browser.navigate_tab("guides")
    card_text = cdp_browser.eval_js(
        f"document.querySelector('[data-guide-card=\"{port_guide['slug']}\"]')?.textContent || ''"
    )
    assert "Applies to:" not in card_text
    cdp_browser.click(f"[data-open-guide='{port_guide['slug']}']")
    cdp_browser.wait_for(
        f"location.hash === '#guides/{port_guide['slug']}' && Boolean(document.getElementById('btn-back-to-guides'))",
        desc="guide reader open with #guides/<slug> hash",
    )
    assert cdp_browser.eval_js("Boolean(document.querySelector('[data-goto-guide-tab]'))") is False
    cdp_browser.click("#app-tab-portfolios")
    cdp_browser.wait_for("location.hash === '#portfolios'", desc="top tab switches cleanly to #portfolios")


def test_t1_f04_05_widget_roster_and_guides_metadata_valid():
    """T1-F04-05: CANONICAL_WIDGET_ROSTER maps portfolio_vs_alternatives to 'portfolios' and guides match APP_TABS."""
    valid_tab_ids = {t["tab_id"] for t in APP_TABS}
    assert "portfolios" in valid_tab_ids
    roster_by_id = {w["widget_id"]: w for w in CANONICAL_WIDGET_ROSTER}
    assert roster_by_id["portfolio_vs_alternatives"]["tab"] == "portfolios"
    for g in list_guides():
        assert g["related_tab"] in valid_tab_ids, f"Guide {g['slug']} has invalid related_tab={g['related_tab']}"


# ---------------------------------------------------------------------------
# F5: Multiple Named Tracked Portfolios Persistence & ebenezer_backup_v1
# ---------------------------------------------------------------------------


def test_t1_f05_01_list_portfolios_contains_primary(e2e_empty_client, e2e_load_sample):
    """T1-F05-01: GET /api/portfolios includes primary portfolio with version, name, sort_order."""
    e2e_load_sample("demo")
    resp = e2e_empty_client.get("/api/portfolios")
    assert resp.status_code == 200
    portfolios = resp.json()["portfolios"]
    primary = next((p for p in portfolios if p["id"] == "primary"), None)
    assert primary is not None
    assert primary["is_primary"] in (True, 1)
    assert isinstance(primary["version"], int) and primary["version"] >= 1
    assert primary["name"]
    assert "sort_order" in primary


def test_t1_f05_02_create_secondary_portfolio_clones_sleeves_and_bumps_rev(e2e_empty_client, e2e_load_sample):
    """T1-F05-02: POST /api/portfolios clones primary sleeves, persists, and increments state_revision."""
    e2e_load_sample("demo")
    rev0 = e2e_empty_client.get("/api/state/revision").json()["state_revision"]
    resp = e2e_empty_client.post(
        "/api/portfolios",
        json={"name": "Tax-Deferred Core", "clone_from_portfolio_id": "primary"},
    )
    assert resp.status_code == 201
    created = resp.json()
    assert created["name"] == "Tax-Deferred Core"
    rev1 = e2e_empty_client.get("/api/state/revision").json()["state_revision"]
    assert rev1 > rev0
    listing = e2e_empty_client.get("/api/portfolios").json()["portfolios"]
    assert any(p["id"] == created["id"] and p["name"] == "Tax-Deferred Core" for p in listing)


def test_t1_f05_03_patch_portfolio_updates_name_and_version(e2e_empty_client, e2e_load_sample):
    """T1-F05-03: PATCH /api/portfolios/{id} updates name, increments version, and bumps state_revision."""
    e2e_load_sample("demo")
    created = e2e_empty_client.post("/api/portfolios", json={"name": "Sleeve Two"}).json()
    v0 = created["version"]
    rev0 = e2e_empty_client.get("/api/state/revision").json()["state_revision"]

    upd = e2e_empty_client.patch(
        f"/api/portfolios/{created['id']}",
        json={"name": "Core Growth", "expected_version": v0},
    )
    assert upd.status_code == 200
    body = upd.json()
    assert body["name"] == "Core Growth"
    assert body["version"] == v0 + 1
    assert e2e_empty_client.get("/api/state/revision").json()["state_revision"] > rev0


def test_t1_f05_04_account_portfolio_assignment_routes_holdings(e2e_empty_client, e2e_load_sample):
    """T1-F05-04: Assigning an investment account to secondary portfolio routes its holdings in dashboard."""
    e2e_load_sample("demo")
    sec = e2e_empty_client.post("/api/portfolios", json={"name": "Roth Growth"}).json()
    accts = e2e_empty_client.get("/api/accounts").json()
    roth_acct = next(a for a in accts if a["account_type"] == "roth")
    upd = e2e_empty_client.patch(
        f"/api/accounts/{roth_acct['id']}",
        json={"portfolio_id": sec["id"], "expected_version": roth_acct["version"]},
    )
    assert upd.status_code == 200
    assert upd.json()["portfolio_id"] == sec["id"]

    dash = e2e_empty_client.get("/api/dashboard").json()
    p_comp = dash["widgets"]["portfolio_vs_alternatives"]
    # Verify secondary portfolio appears in tracked_portfolios / portfolios list with non-zero balance or holdings
    tracked = p_comp.get("tracked_portfolios") or p_comp.get("multi_portfolios") or []
    sec_entry = next((p for p in tracked if p.get("id") == sec["id"] or p.get("portfolio_id") == sec["id"]), None)
    assert sec_entry is not None, f"Secondary portfolio missing from dashboard comparison: {list(p_comp.keys())}"
    assert float(sec_entry.get("liquid_balance", sec_entry.get("total_value", 0.0))) > 0.0


def test_t1_f05_05_multi_portfolio_backup_round_trip(e2e_empty_client, e2e_load_sample):
    """T1-F05-05: Exported ebenezer_backup_v1 preserves portfolios, portfolio_sleeves.portfolio_id, accounts.portfolio_id, and tracked_market_tickers."""
    e2e_load_sample("demo")
    prof = e2e_empty_client.get("/api/profile").json()
    patch_tickers = e2e_empty_client.patch(
        "/api/profile",
        json={"tracked_market_tickers": "VTI, VXUS, ^TNX", "expected_version": prof["version"]},
    )
    assert patch_tickers.status_code == 200
    sec = e2e_empty_client.post("/api/portfolios", json={"name": "Income Sleeve"}).json()
    sec_id = sec["id"]

    put_resp = e2e_empty_client.put(
        f"/api/portfolios/{sec_id}/strategy",
        json={
            "sleeves": [
                {"ticker": "SPY", "target_weight_pct": 70.0, "trend_rule": "MMA"},
                {"ticker": "TLT", "target_weight_pct": 30.0, "trend_rule": "none"},
            ]
        },
    )
    assert put_resp.status_code == 200

    accts = e2e_empty_client.get("/api/accounts").json()
    taxable = next(a for a in accts if a["account_type"] == "taxable")
    e2e_empty_client.patch(
        f"/api/accounts/{taxable['id']}",
        json={"portfolio_id": sec_id, "expected_version": taxable["version"]},
    )

    backup = e2e_empty_client.get("/api/backup/export").json()
    assert "portfolios" in backup["tables"]
    assert any(p["id"] == sec_id for p in backup["tables"]["portfolios"])
    assert any(s.get("portfolio_id") == sec_id for s in backup["tables"]["portfolio_sleeves"])
    assert any(a["id"] == taxable["id"] and a.get("portfolio_id") == sec_id for a in backup["tables"]["accounts"])

    # Wipe DB using empty.json then restore backup
    e2e_load_sample("empty")
    assert len(e2e_empty_client.get("/api/accounts").json()) == 0
    reimp = e2e_empty_client.post("/api/backup/import", json=backup)
    assert reimp.status_code == 200

    restored_portfolios = e2e_empty_client.get("/api/portfolios").json()["portfolios"]
    assert any(p["id"] == sec_id and p["name"] == "Income Sleeve" for p in restored_portfolios)
    restored_accts = e2e_empty_client.get("/api/accounts").json()
    restored_taxable = next(a for a in restored_accts if a["id"] == taxable["id"])
    assert restored_taxable["portfolio_id"] == sec_id
    assert e2e_empty_client.get("/api/profile").json()["tracked_market_tickers"] == "VTI, VXUS, ^TNX"


# ---------------------------------------------------------------------------
# F6: Market Strip Backend & Seeded Tickers
# ---------------------------------------------------------------------------


def test_t1_f06_01_default_tracked_market_tickers_seeded(e2e_empty_client):
    """T1-F06-01: Default tracked_market_tickers is 'DIA, SPY, QQQ, ^IRX, ^TNX' and market_strip returns all 5."""
    prof = e2e_empty_client.get("/api/profile").json()
    assert prof["tracked_market_tickers"] == "DIA, SPY, QQQ, ^IRX, ^TNX"
    dash = e2e_empty_client.get("/api/dashboard").json()
    strip = dash["market_strip"]
    assert [row["ticker"] for row in strip] == ["DIA", "SPY", "QQQ", "^IRX", "^TNX"]


def test_t1_f06_02_market_strip_item_schema_and_20d_sparklines(
    e2e_empty_client, e2e_load_sample, empty_db_path
):
    """T1-F06-02: Each market_strip item has 1-day delta fields and 1-day session sparkline arrays."""
    from datetime import datetime, timedelta, timezone
    from ebenezer.finance.date_utils import get_latest_settled_trading_date
    from ebenezer.snapshot_sync import clear_dashboard_payload_cache

    e2e_load_sample("demo")
    dash_stale = e2e_empty_client.get("/api/dashboard").json()
    if dash_stale["market_price_freshness"]["is_stale"]:
        for item in dash_stale["market_strip"]:
            assert item["change_dollars"] is None
            assert item["change_pct"] is None

    from ebenezer.finance.date_utils import get_nyse_display_session_info

    disp = get_nyse_display_session_info()
    settled_dt = get_latest_settled_trading_date()
    prev_dt = get_latest_settled_trading_date(
        datetime.combine(settled_dt - timedelta(days=1), datetime.max.time(), tzinfo=timezone.utc)
    )
    with get_db_connection(db_path=empty_db_path, write=True) as conn:
        for sym in ("DIA", "SPY", "QQQ", "^IRX", "^TNX"):
            last_two = conn.execute(
                """
                SELECT open_price, close_price, adj_close, rf_rate
                FROM market_prices
                WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod'
                ORDER BY price_date DESC
                LIMIT 2
                """,
                (sym,),
            ).fetchall()
            latest_r, prev_r = last_two[0], last_two[1]
            conn.executemany(
                """
                INSERT OR REPLACE INTO market_prices (
                    ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                ) VALUES (?, ?, ?, ?, ?, ?, 'eod')
                """,
                [
                    (sym, prev_dt.isoformat(), prev_r["open_price"], prev_r["close_price"], prev_r["adj_close"], prev_r["rf_rate"]),
                    (sym, settled_dt.isoformat(), latest_r["open_price"], latest_r["close_price"], latest_r["adj_close"], latest_r["rf_rate"]),
                ],
            )
            if disp["is_open_or_settling"]:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO intraday_quotes (
                        ticker, session_date, open_price, last_price, prev_close,
                        session_start_ts, session_end_ts, quote_ts, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sym,
                        disp["active_display_session_iso"],
                        latest_r["open_price"],
                        latest_r["close_price"],
                        prev_r["close_price"],
                        disp["session_start_ts"],
                        disp["session_end_ts"],
                        disp["session_start_ts"] + 3600,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
    clear_dashboard_payload_cache()
    strip = e2e_empty_client.get("/api/dashboard").json()["market_strip"]
    assert len(strip) == 5
    for item in strip:
        for req_key in (
            "ticker",
            "name",
            "is_yield_index",
            "open_price",
            "last_price",
            "prev_close",
            "change_dollars",
            "change_pct",
            "as_of_date",
            "sparkline_closes",
            "sparkline_source",
        ):
            assert req_key in item, f"Missing '{req_key}' in market_strip item {item.get('ticker')}"
        assert item["sparkline_source"] in ("intraday_5m", "intraday_open_last", "eod_ohlc")
        assert len(item["sparkline_closes"]) >= 2
        assert float(item["sparkline_closes"][-1]) == pytest.approx(float(item["last_price"]), abs=1e-4)
        expected_chg = float(item["last_price"]) - float(item["prev_close"])
        assert float(item["change_dollars"]) == pytest.approx(expected_chg, abs=0.02)
        if item["ticker"].startswith("^"):
            assert item["is_yield_index"] is True
        else:
            assert item["is_yield_index"] is False


def test_t1_f06_03_custom_tracked_market_tickers_order_preserved(e2e_empty_client, e2e_load_sample):
    """T1-F06-03: Updating tracked_market_tickers updates market_strip tickers and order."""
    e2e_load_sample("demo")
    prof = e2e_empty_client.get("/api/profile").json()
    upd = e2e_empty_client.patch(
        "/api/profile",
        json={"tracked_market_tickers": "SPY, IWM, ^TNX", "expected_version": prof["version"]},
    )
    assert upd.status_code == 200
    strip = e2e_empty_client.get("/api/dashboard").json()["market_strip"]
    assert [row["ticker"] for row in strip] == ["SPY", "IWM", "^TNX"]


def _advance_held_tickers_to_settled_session(db_path: Path) -> None:
    """Copies the latest two EOD bars of each held ticker onto the current settled (and active open) NYSE session."""
    from datetime import datetime, timedelta, timezone
    from ebenezer.finance.date_utils import get_latest_settled_trading_date, get_nyse_display_session_info

    disp = get_nyse_display_session_info()
    settled_dt = get_latest_settled_trading_date()
    prev_dt = get_latest_settled_trading_date(
        datetime.combine(settled_dt - timedelta(days=1), datetime.max.time(), tzinfo=timezone.utc)
    )
    with get_db_connection(db_path=db_path, write=True) as conn:
        held_syms = [
            str(r["ticker"]).upper()
            for r in conn.execute(
                "SELECT DISTINCT ticker FROM transactions WHERE ticker IS NOT NULL AND TRIM(ticker) != '' AND ticker != 'CASH'"
            ).fetchall()
        ]
        for sym in held_syms:
            last_two = conn.execute(
                """
                SELECT open_price, close_price, adj_close, rf_rate
                FROM market_prices
                WHERE ticker = ? AND COALESCE(source, 'eod') = 'eod'
                ORDER BY price_date DESC
                LIMIT 2
                """,
                (sym,),
            ).fetchall()
            if len(last_two) == 2:
                latest_r, prev_r = last_two[0], last_two[1]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO market_prices (
                        ticker, price_date, open_price, close_price, adj_close, rf_rate, source
                    ) VALUES (?, ?, ?, ?, ?, ?, 'eod')
                    """,
                    [
                        (sym, prev_dt.isoformat(), prev_r["open_price"], prev_r["close_price"], prev_r["adj_close"], prev_r["rf_rate"]),
                        (sym, settled_dt.isoformat(), latest_r["open_price"], latest_r["close_price"], latest_r["adj_close"], latest_r["rf_rate"]),
                    ],
                )
                if disp["is_open_or_settling"]:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO intraday_quotes (
                            ticker, session_date, open_price, last_price, prev_close,
                            session_start_ts, session_end_ts, quote_ts, fetched_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sym,
                            disp["active_display_session_iso"],
                            latest_r["open_price"],
                            latest_r["close_price"],
                            prev_r["close_price"],
                            disp["session_start_ts"],
                            disp["session_end_ts"],
                            disp["session_start_ts"] + 3600,
                            datetime.now(timezone.utc).isoformat(),
                        ),
                    )


def test_t1_f06_04_portfolio_today_change_and_unrealized_gain_ground_truth(
    e2e_empty_client, e2e_load_sample, empty_db_path
):
    """T1-F06-04: portfolio_buckets suppresses Today's +/- when stale and matches sum of positions when current."""
    e2e_load_sample("demo")
    stale_dash = e2e_empty_client.get("/api/dashboard").json()
    if stale_dash["market_price_freshness"]["is_stale"]:
        assert stale_dash["widgets"]["net_worth_buckets"]["today_change_dollars"] is None

    _advance_held_tickers_to_settled_session(empty_db_path)
    dash = e2e_empty_client.get("/api/dashboard").json()
    buckets = dash["widgets"]["net_worth_buckets"]
    gt_buckets = compute_portfolio_buckets(db_path=empty_db_path)

    for k in ("today_change_dollars", "today_change_pct", "total_unrealized_gain", "total_unrealized_gain_pct"):
        assert k in buckets, f"Missing '{k}' in net_worth_buckets"
        assert buckets[k] == pytest.approx(gt_buckets[k], abs=0.02)

    sum_pos_day = sum(float(p["day_change_dollars"]) for p in buckets["positions"])
    assert float(buckets["today_change_dollars"]) == pytest.approx(sum_pos_day, abs=0.05)


def test_t1_f06_05_position_level_day_change_and_unrealized_pct(
    e2e_empty_client, e2e_load_sample, empty_db_path
):
    """T1-F06-05: Every position row exposes prev_close, day_change_dollars (None when stale, exact when current), day_change_pct, unrealized_gain_pct."""
    e2e_load_sample("demo")
    _advance_held_tickers_to_settled_session(empty_db_path)
    positions = e2e_empty_client.get("/api/dashboard").json()["widgets"]["net_worth_buckets"]["positions"]
    assert len(positions) >= 2
    for pos in positions:
        for k in ("prev_close", "day_change_dollars", "day_change_pct", "unrealized_gain_pct"):
            assert k in pos, f"Missing '{k}' on position {pos.get('ticker')}"
        shares = float(pos["shares"])
        expected_day = (float(pos["live_price"]) - float(pos["prev_close"])) * shares
        assert float(pos["day_change_dollars"]) == pytest.approx(expected_day, abs=0.05)


# ---------------------------------------------------------------------------
# F7: Today's Trade Highlights & High-Res Zoom Backtest API
# ---------------------------------------------------------------------------


def test_t1_f07_01_trade_highlights_detects_only_flipped_sleeves(e2e_empty_client, e2e_load_sample, empty_db_path):
    """T1-F07-01: trade_highlights lists ONLY sleeves where signal_changed_today == True on latest bar."""
    e2e_load_sample("demo")
    prev_sig, latest_sig = seed_latest_bar_signal_flip(empty_db_path, ticker="SPY", rule="MA")
    assert abs(latest_sig - prev_sig) > 1e-4

    e2e_empty_client.put(
        "/api/portfolio/strategy",
        json={
            "sleeves": [
                {"ticker": "SPY", "target_weight_pct": 60.0, "trend_rule": "MA"},
                {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
            ]
        },
    )
    dash = e2e_empty_client.get("/api/dashboard").json()
    p_comp = dash["widgets"]["portfolio_vs_alternatives"]
    highlights = p_comp["trade_highlights"]
    assert len(highlights) >= 1
    assert all(h["signal_changed_today"] is True for h in highlights)
    assert [h["ticker"] for h in highlights] == ["SPY"]
    spy_row = next(r for r in p_comp["allocation_drift"]["rows"] if r["ticker"] == "SPY")
    assert spy_row["signal_changed_today"] is True
    assert "prev_signal" in spy_row and "delta_exposure_pct" in spy_row


def test_t1_f07_02_buy_and_hold_emits_empty_trade_highlights(e2e_empty_client, e2e_load_sample):
    """T1-F07-02: Pure Buy & Hold sleeves emit empty trade_highlights=[] and signal_changed_today=False."""
    e2e_load_sample("demo")
    e2e_empty_client.put(
        "/api/portfolio/strategy",
        json={
            "sleeves": [
                {"ticker": "VTI", "target_weight_pct": 60.0, "trend_rule": "none"},
                {"ticker": "BND", "target_weight_pct": 40.0, "trend_rule": "none"},
            ]
        },
    )
    p_comp = e2e_empty_client.get("/api/dashboard").json()["widgets"]["portfolio_vs_alternatives"]
    assert p_comp["trade_highlights"] == []
    assert all(r["signal_changed_today"] is False for r in p_comp["allocation_drift"]["rows"])


def test_t1_f07_03_portfolio_backtest_full_window_curves_and_metrics(e2e_empty_client, e2e_load_sample):
    """T1-F07-03: GET /api/portfolio/backtest returns high-res curves and 6 canonical metrics."""
    e2e_load_sample("demo")
    resp = e2e_empty_client.get("/api/portfolio/backtest", params={"portfolio_id": "primary"})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["dates"]) >= 250
    target = data["series"][0]
    assert len(target["growth_of_10000"]) == len(data["dates"])
    assert len(target["drawdown_pct"]) == len(data["dates"])
    assert len(target["exposure_pct"]) == len(data["dates"])
    for metric_key in ("cagr", "volatility_sigma", "max_drawdown", "sharpe_ratio", "sortino_ratio", "time_in_market"):
        assert metric_key in target["metrics"]


def test_t1_f07_04_portfolio_backtest_3y_zoom_rebased_and_matches_core_math(e2e_empty_client, e2e_load_sample):
    """T1-F07-04: Sliced [start, end] backtest rebases to $10,000 / 0% drawdown and matches core.py math."""
    e2e_load_sample("demo")
    full = e2e_empty_client.get("/api/portfolio/backtest", params={"portfolio_id": "primary"}).json()
    all_dates = full["dates"]
    end_dt = all_dates[-1]
    start_dt = all_dates[max(0, len(all_dates) - 756)]  # ~3 trading years

    sliced = e2e_empty_client.get(
        "/api/portfolio/backtest",
        params={"portfolio_id": "primary", "start": start_dt, "end": end_dt},
    )
    assert sliced.status_code == 200
    s_data = sliced.json()
    assert s_data["dates"][0] >= start_dt
    assert s_data["dates"][-1] <= end_dt

    target = s_data["series"][0]
    eq = target["growth_of_10000"]
    dd = target["drawdown_pct"]
    exp_pct = target["exposure_pct"]
    assert eq[0] == pytest.approx(10000.0, abs=0.05)
    assert dd[0] == pytest.approx(0.0, abs=0.05)

    # Independent verification with ebenezer.finance.core
    import numpy as np

    eq_arr = np.asarray(eq, dtype=float)
    years = compute_calendar_years(s_data["dates"][0], s_data["dates"][-1])
    assert target["metrics"]["cagr"] == pytest.approx(
        calculate_cagr(float(eq_arr[-1]), float(eq_arr[0]), years) * 100.0, abs=0.15
    )
    assert target["metrics"]["volatility_sigma"] == pytest.approx(
        calculate_annualized_volatility(eq_arr, 252), abs=0.15
    )
    assert target["metrics"]["max_drawdown"] == pytest.approx(
        calculate_max_drawdown(eq_arr) * 100.0, abs=0.15
    )
    assert target["metrics"]["time_in_market"] == pytest.approx(
        calculate_time_in_market(np.asarray(exp_pct, dtype=float) / 100.0), abs=0.2
    )


def test_t1_f07_05_portfolio_backtest_secondary_portfolio_isolated(e2e_empty_client, e2e_load_sample):
    """T1-F07-05: GET /api/portfolio/backtest?portfolio_id=<sec_id> evaluates secondary portfolio sleeves."""
    e2e_load_sample("demo")
    sec = e2e_empty_client.post("/api/portfolios", json={"name": "Treasury Only"}).json()
    e2e_empty_client.put(
        f"/api/portfolios/{sec['id']}/strategy",
        json={"sleeves": [{"ticker": "TLT", "target_weight_pct": 100.0, "trend_rule": "none"}]},
    )
    prim_bt = e2e_empty_client.get("/api/portfolio/backtest", params={"portfolio_id": "primary"}).json()
    sec_bt = e2e_empty_client.get("/api/portfolio/backtest", params={"portfolio_id": sec["id"]}).json()
    assert prim_bt["series"][0]["metrics"]["cagr"] != sec_bt["series"][0]["metrics"]["cagr"]


# ---------------------------------------------------------------------------
# F8: Sankey Window, Filtered Transactions & Nominal Projections APIs
# ---------------------------------------------------------------------------


def test_t1_f08_01_overview_sankey_12m_endpoint(e2e_empty_client, e2e_load_sample):
    """T1-F08-01: GET /api/overview/sankey returns sorted categories, sources, taxes, savings, principal_draw."""
    e2e_load_sample("demo")
    start_12m = months_ago_iso(12)
    end_today = relative_date(0)
    resp = e2e_empty_client.get(
        "/api/overview/sankey",
        params={"start_date": start_12m, "end_date": end_today},
    )
    assert resp.status_code == 200
    sk = resp.json()
    for key in ("sources", "categories", "taxes_paid", "net_savings", "principal_draw", "start_date", "end_date"):
        assert key in sk, f"Missing '{key}' in /api/overview/sankey"
    amts = [float(c["amount"]) for c in sk["categories"]]
    assert amts == sorted(amts, reverse=True)


def test_t1_f08_02_overview_sankey_custom_windows_untruncated(e2e_empty_client, e2e_load_sample):
    """T1-F08-02: GET /api/overview/sankey custom 90d vs YTD vs Prior Yr returns untruncated categories."""
    e2e_load_sample("demo")
    end_today = relative_date(0)
    s90 = e2e_empty_client.get(
        "/api/overview/sankey", params={"start_date": relative_date(-90), "end_date": end_today}
    ).json()
    s12 = e2e_empty_client.get(
        "/api/overview/sankey", params={"start_date": months_ago_iso(12), "end_date": end_today}
    ).json()
    assert sum(float(c["amount"]) for c in s12["categories"]) >= sum(
        float(c["amount"]) for c in s90["categories"]
    )


def test_t1_f08_03_transactions_multi_filter_and_envelope(e2e_empty_client, e2e_load_sample):
    """T1-F08-03: GET /api/transactions filters by account_id, date range, category, search, limit."""
    e2e_load_sample("demo")
    accts = e2e_empty_client.get("/api/accounts").json()
    checking = next(a for a in accts if a["account_type"] == "checking")
    start_dt = months_ago_iso(12)
    end_dt = relative_date(0)
    ins = e2e_empty_client.post(
        "/api/transactions",
        json={
            "account_id": checking["id"],
            "posted_date": relative_date(-2),
            "tx_type": "cash_out",
            "payee": "FilterProbe MarketCo",
            "amount": -54.32,
            "category": "groceries",
            "memo": "weekly basket",
        },
    )
    assert ins.status_code == 200

    resp = e2e_empty_client.get(
        "/api/transactions",
        params={
            "account_id": checking["id"],
            "start_date": start_dt,
            "end_date": end_dt,
            "category": "groceries",
            "search": "FilterProbe",
            "limit": 250,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "transactions" in body and "total_count" in body and "truncated" in body
    assert body["total_count"] >= 1
    assert body["total_count"] >= len(body["transactions"])
    for tx in body["transactions"]:
        assert tx["account_id"] == checking["id"]
        assert start_dt <= tx["posted_date"] <= end_dt
        cat_match = tx.get("category") == "groceries" or any(
            sp.get("category") == "groceries" for sp in tx.get("splits", [])
        )
        assert cat_match
        blob = f"{tx.get('payee', '')} {tx.get('memo', '')}".lower()
        assert "filterprobe" in blob


def test_t1_f08_04_transactions_category_filter_matches_child_splits(e2e_empty_client, e2e_load_sample):
    """T1-F08-04: GET /api/transactions?category=dining matches parent transactions via child split legs."""
    e2e_load_sample("demo")
    checking = next(a for a in e2e_empty_client.get("/api/accounts").json() if a["account_type"] == "checking")
    unique_payee = "E2E Split Merchant Unique"
    create = e2e_empty_client.post(
        "/api/transactions",
        json={
            "account_id": checking["id"],
            "posted_date": relative_date(-1),
            "tx_type": "cash_out",
            "payee": unique_payee,
            "amount": -120.0,
            "splits": [
                {"amount": -80.0, "category": "groceries", "memo": "food"},
                {"amount": -40.0, "category": "dining", "memo": "cafe"},
            ],
        },
    )
    assert create.status_code == 200
    res = e2e_empty_client.get("/api/transactions", params={"category": "dining", "search": unique_payee}).json()
    assert res["total_count"] == 1
    assert res["transactions"][0]["payee"] == unique_payee


def test_t1_f08_05_nominal_projection_series_match_inflation_compounding(e2e_empty_client, e2e_load_sample):
    """T1-F08-05: decumulation_tax_projection emits nominal series matching real * (1 + pi)^t."""
    e2e_load_sample("early_retiree")
    prof = e2e_empty_client.get("/api/profile").json()
    e2e_empty_client.patch(
        "/api/profile",
        json={"inflation_rate": 0.03, "expected_version": prof["version"]},
    )
    decum = e2e_empty_client.get("/api/dashboard").json()["widgets"]["decumulation_tax_projection"]
    pi = float(decum["inflation_rate"])
    assert pi == pytest.approx(0.03, abs=1e-6)
    for k in ("nominal_trajectory", "nominal_naive_trajectory", "nominal_retirement_wealth_cone"):
        assert k in decum, f"Missing '{k}' in decumulation_tax_projection"
    real_rows = decum["trajectory"]
    nom_rows = decum["nominal_trajectory"]
    assert len(nom_rows) == len(real_rows) and len(real_rows) >= 5
    # Year index t=5 check on total ending wealth
    t = 5
    r_tot = float(real_rows[t]["total_bal"])
    n_tot = float(nom_rows[t]["total_bal"])
    if r_tot > 0:
        assert n_tot == pytest.approx(r_tot * ((1.0 + pi) ** t), rel=0.01)


# ---------------------------------------------------------------------------
# F9: Modular 6-Script JS Split, Global App Bar Popover & Single Refresh
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t1_f09_01_modular_js_load_order_and_legacy_app_js_removed(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F09-01: Scripts load in exact 30-script dependency order and /static/js/app.js returns 404."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    status_old, _ = api_json(e2e_live_server.base_url, "GET", "/static/js/app.js")
    assert status_old == 404

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    srcs = cdp_browser.eval_js(
        "Array.from(document.querySelectorAll('script[src]')).map(s => s.getAttribute('src'))"
    )
    expected_paths = [
        "/static/vendor/plotly.min.js",
        "/static/js/eb_text_key.js",
        "/static/js/eb_core.js",
        "/static/js/eb_input_bounds.js",
        "/static/js/eb_dialogs_and_sync.js",
        "/static/js/eb_static_demo.js",
        "/static/js/eb_categories.js",
        "/static/js/eb_charts_shared.js",
        "/static/js/eb_guides_legal.js",
        "/static/js/eb_welcome_wizard.js",
        "/static/js/tab_overview.js",
        "/static/js/accounts/register_filter_sort.js",
        "/static/js/accounts/accounts_and_register_render.js",
        "/static/js/accounts/tx_and_split_dialogs.js",
        "/static/js/accounts/reconcile_dialog.js",
        "/static/js/accounts/import_dialogs.js",
        "/static/js/accounts/register_inline_edit.js",
        "/static/js/tab_accounts.js",
        "/static/js/portfolios/port_state_and_helpers.js",
        "/static/js/portfolios/port_market_and_positions.js",
        "/static/js/portfolios/port_charts_and_trades.js",
        "/static/js/portfolios/port_strategy_and_dialogs.js",
        "/static/js/tab_portfolios.js",
        "/static/js/projections/proj_state_and_whatif.js",
        "/static/js/projections/proj_lifecycle_stages.js",
        "/static/js/projections/proj_ss_sweep.js",
        "/static/js/projections/proj_decumulation_and_capex.js",
        "/static/js/projections/proj_charts.js",
        "/static/js/tab_projections.js",
        "/static/js/tab_reports.js",
        "/static/js/eb_settings_network.js",
        "/static/js/settings/settings_mcp_connect.js",
        "/static/js/settings/settings_tax_and_deductions.js",
        "/static/js/tab_settings.js",
    ]
    assert len(srcs) >= len(expected_paths)
    cleaned = [s.split("?")[0] for s in srcs]
    assert cleaned[-len(expected_paths) :] == expected_paths


@pytest.mark.gui
def test_t1_f09_02_window_wc_global_contract_and_tab_navigation(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F09-02: window.WC exposes state, api, fmt, ui, registerTab, selectAppTab and switches all 7 tabs."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    contract = cdp_browser.eval_js(
        """(() => ({
            hasState: typeof window.WC?.state === 'object',
            hasApi: typeof window.WC?.api === 'object',
            hasFmt: typeof window.WC?.fmt === 'object',
            hasUi: typeof window.WC?.ui === 'object',
            hasRegisterTab: typeof window.WC?.registerTab === 'function',
            hasSelectAppTab: typeof window.WC?.selectAppTab === 'function',
        }))()"""
    )
    assert all(contract.values()), f"Incomplete window.WC contract: {contract}"
    for tab in ("overview", "accounts", "portfolios", "projections", "reports", "guides", "settings"):
        cdp_browser.navigate_tab(tab)


@pytest.mark.gui
def test_t1_f09_03_app_bar_consolidated_no_legacy_pill_or_card_refresh(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F09-03: App Bar has single freshness popover + #btn-refresh-now, zero 'Saved on this computer' or card refresh."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    for tab in ("overview", "accounts", "portfolios", "projections", "reports", "settings"):
        cdp_browser.navigate_tab(tab)
        info = cdp_browser.eval_js(
            """(() => ({
                hasLegacyPill: Boolean(document.getElementById('runtime-mode-pill')),
                hasLegacyText: document.body.innerText.includes('Saved on this computer'),
                refreshBtns: document.querySelectorAll('[data-refresh-widget]').length,
                appBarRefresh: Boolean(document.getElementById('btn-refresh-now')),
                appBarPopovers: document.querySelectorAll('.app-bar-actions [popovertarget]').length,
            }))()"""
        )
        assert not info["hasLegacyPill"]
        assert not info["hasLegacyText"]
        assert info["refreshBtns"] == 0
        assert info["appBarRefresh"] is True
        assert info["appBarPopovers"] == 1


# ---------------------------------------------------------------------------
# F10: Overview Tab Overhaul (3 Donuts + Upgraded Sankey)
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t1_f10_01_overview_renders_3_donuts_and_zero_minor_kpis(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F10-01: Overview renders 3 center-annotated Donuts across 2 cards and 0 minor KPI cards."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    overview_dom = cdp_browser.eval_js(
        """(() => {
            const text = document.getElementById('dashboard-grid').innerText;
            const kpis = document.querySelectorAll('#dashboard-grid .kpi-strip, #dashboard-grid .kpi-card');
            return {
                hasNetWorthTitle: text.includes('Net Worth & Asset Mix'),
                hasLiquidTitle: text.includes('Liquid Asset Mix'),
                hasRunRateTitle: text.includes('Income, Spending & Savings') || text.includes('Annual Budget & Withdrawal Rate'),
                minorKpiCount: kpis.length,
                donutCount: document.querySelectorAll('#dashboard-grid [data-donut], #dashboard-grid .donut-chart, #dashboard-grid .eb-donut').length,
            };
        })()"""
    )
    assert overview_dom["hasNetWorthTitle"]
    assert overview_dom["hasLiquidTitle"]
    assert overview_dom["hasRunRateTitle"]
    assert overview_dom["minorKpiCount"] == 0
    assert overview_dom["donutCount"] >= 3


@pytest.mark.gui
def test_t1_f10_02_overview_debt_pill_popover_when_liabilities_exist(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F10-02: Net Worth & Asset Mix renders crimson debt pill + popover when liabilities < 0."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    # Ensure a credit card liability exists
    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    cc = next((a for a in accts if a["account_type"] in ("credit_card", "loan")), None)
    if cc is None:
        st_cc, cc = api_json(
            e2e_live_server.base_url,
            "POST",
            "/api/accounts",
            {"name": "E2E Mortgage", "account_type": "loan"},
        )
        assert st_cc in (200, 201)
    st_tx, _ = api_json(
        e2e_live_server.base_url,
        "POST",
        "/api/transactions",
        {
            "account_id": cc["id"],
            "posted_date": relative_date(-2),
            "tx_type": "cash_out",
            "payee": "Loan Balance",
            "amount": -25000.0,
            "category": "housing",
        },
    )
    assert st_tx in (200, 201)
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    pill_sel = cdp_browser.eval_js(
        """(() => {
            const p = document.querySelector('#dashboard-grid [data-debt-pill], #dashboard-grid .debt-pill[popovertarget]');
            if (!p) return null;
            if (!p.id) p.setAttribute('data-e2e-debt', '1');
            return p.id ? '#' + p.id : '[data-e2e-debt="1"]';
        })()"""
    )
    assert pill_sel is not None, "Expected crimson debt pill with popover when liabilities exist"
    cdp_browser.verify_popover_toggle(pill_sel)


@pytest.mark.gui
def test_t1_f10_03_overview_run_rate_donut_phase_aware_and_info_popover(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F10-03: Overview cash_flow_run_rate shows Income, Spending & Savings when working, Annual Budget & Withdrawal Rate when retired, and info popover."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    txt_working = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "Income, Spending & Savings" in txt_working
    assert "Savings Rate" in txt_working

    rr_pop_sel = cdp_browser.eval_js(
        """(() => {
            const card = document.querySelector('#dashboard-grid [data-widget-id="cash_flow_run_rate"]');
            const trig = card ? card.querySelector('[popovertarget]') : null;
            if (!trig) return null;
            if (!trig.id) trig.setAttribute('data-e2e-rr-pop', '1');
            return trig.id ? '#' + trig.id : '[data-e2e-rr-pop="1"]';
        })()"""
    )
    assert rr_pop_sel is not None, "Missing info popover trigger in cash_flow_run_rate card"
    pop_id = cdp_browser.eval_js(f"document.querySelector({json.dumps(rr_pop_sel)}).getAttribute('popovertarget')")
    pop_txt = cdp_browser.eval_js(f"document.getElementById({json.dumps(pop_id)}).textContent || ''")
    assert any(tok in pop_txt.lower() for tok in ("amortiz", "big purchase", "replace", "run-rate", "annual"))
    assert "when working with earned income" in pop_txt.lower()
    assert "when retired" in pop_txt.lower()
    cdp_browser.verify_popover_toggle(rr_pop_sel)

    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.goto("/", reload=True)
    txt_ret = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "Annual Budget & Withdrawal Rate" in txt_ret
    assert "Withdrawal Rate" in txt_ret
    assert "Savings Rate" not in txt_ret


@pytest.mark.gui
def test_t1_f10_04_overview_sankey_dates_pills_and_legend(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F10-04: Sankey defaults to Last 12M From/To dates, quick pills switch via sankey_by_period without raw refetch, custom dates fetch /api/overview/sankey, legend visible."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")

    sankey_state = cdp_browser.eval_js(
        """(() => {
            const inputs = Array.from(document.querySelectorAll('#dashboard-grid input[type="date"]'));
            const btns = Array.from(document.querySelectorAll('#dashboard-grid button')).map(b => b.textContent.trim());
            return {
                dateValues: inputs.map(i => i.value),
                has12M: btns.includes('12M'),
                hasPriorYr: btns.includes('Prior Yr'),
                hasYTD: btns.includes('YTD'),
                hasLegend: Boolean(document.querySelector('#dashboard-grid [data-sankey-legend], #dashboard-grid .sankey-legend')),
            };
        })()"""
    )
    assert len(sankey_state["dateValues"]) == 2
    assert sankey_state["has12M"] and sankey_state["hasPriorYr"] and sankey_state["hasYTD"]
    assert sankey_state["hasLegend"]

    cdp_browser.clear_fetch_log()
    ytd_sel = cdp_browser.eval_js(
        """(() => {
            const b = Array.from(document.querySelectorAll('#dashboard-grid button')).find(x => x.textContent.trim() === 'YTD');
            if (!b) return null;
            if (!b.id) b.setAttribute('data-e2e-ytd', '1');
            return b.id ? '#' + b.id : '[data-e2e-ytd="1"]';
        })()"""
    )
    assert ytd_sel is not None
    cdp_browser.click(ytd_sel)
    ytd_dates = cdp_browser.eval_js(
        """(() => Array.from(document.querySelectorAll('#dashboard-grid input[type="date"]')).map(i => i.value))()"""
    )
    assert len(ytd_dates) == 2 and ytd_dates[0].endswith("-01-01")
    fetches_ytd = cdp_browser.get_fetch_log()
    assert not any("/api/overview/sankey" in f["url"] for f in fetches_ytd)

    cdp_browser.clear_fetch_log()
    custom_start = f"{ytd_dates[0][:4]}-01-02"
    cdp_browser.set_value("#sankey-start-date", custom_start, fire_change=True)
    cdp_browser.wait_for(
        "(window.__wcFetchHistory || []).some(f => String(f.url || '').includes('/api/overview/sankey'))",
        desc="custom date /api/overview/sankey fetch",
    )
    fetches_custom = cdp_browser.get_fetch_log()
    assert any("/api/overview/sankey" in f["url"] for f in fetches_custom)


@pytest.mark.gui
def test_t1_f10_05_overview_sankey_topn_memory_regroup_and_big_purchases_link(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T1-F10-05: Changing Top N regroups in memory without API fetch; Big Purchases link navigates to #projections."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")

    topn_sel = cdp_browser.eval_js(
        """(() => {
            const inp = document.querySelector('#dashboard-grid input[type="number"][min="3"][max="50"]');
            if (!inp) return null;
            if (!inp.id) inp.setAttribute('data-e2e-topn', '1');
            return inp.id ? '#' + inp.id : '[data-e2e-topn="1"]';
        })()"""
    )
    assert topn_sel is not None
    cdp_browser.clear_fetch_log()
    cdp_browser.set_value(topn_sel, "4")
    fetches = cdp_browser.get_fetch_log()
    assert not any("/api/overview/sankey" in f["url"] for f in fetches), (
        f"Top N regrouping should happen in memory without extra /api/overview/sankey fetch: {fetches}"
    )

    capex_link = cdp_browser.eval_js(
        """(() => {
            const el = Array.from(document.querySelectorAll('#dashboard-grid a, #dashboard-grid button'))
                .find(x => (x.textContent || '').toLowerCase().includes('big purchase'));
            if (!el) return null;
            if (!el.id) el.setAttribute('data-e2e-capex-link', '1');
            return el.id ? '#' + el.id : '[data-e2e-capex-link="1"]';
        })()"""
    )
    assert capex_link is not None
    cdp_browser.click(capex_link)
    cdp_browser.wait_for("location.hash.includes('projections')", desc="Big Purchases link navigates to Projections")


# ---------------------------------------------------------------------------
# F11: Accounts Tab Overhaul & Smart Merged Dialogs
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t1_f11_01_accounts_plain_text_type_and_dialog_hide_delete(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F11-01: Account rows show plain-text Type (no inline select); Hide & Delete live inside #account-add-dialog."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    cdp_browser.navigate_tab("accounts")

    inline_selects = cdp_browser.eval_js(
        "document.querySelectorAll('#dashboard-grid table select[data-action=\"change-account-type\"]').length"
    )
    assert inline_selects == 0
    row_buttons = cdp_browser.eval_js(
        "document.querySelectorAll('#dashboard-grid table [data-toggle-account-closed], #dashboard-grid table [data-delete-account]').length"
    )
    assert row_buttons == 0

    edit_btn = cdp_browser.eval_js(
        """(() => {
            const b = document.querySelector('[data-edit-account]');
            if (!b) return null;
            b.setAttribute('data-e2e-edit-acct', '1');
            return '[data-e2e-edit-acct="1"]';
        })()"""
    )
    assert edit_btn is not None
    cdp_browser.click(edit_btn)
    cdp_browser.wait_for("document.getElementById('account-add-dialog').open === true", desc="account edit dialog open")
    dlg_checks = cdp_browser.eval_js(
        """(() => {
            const d = document.getElementById('account-add-dialog');
            const hasHide = Boolean(d.querySelector('#acct-add-closed, input[name="is_closed"]'));
            const hasDel = Array.from(d.querySelectorAll('button')).some(b => /delete account/i.test(b.textContent));
            return { hasHide, hasDel };
        })()"""
    )
    assert dlg_checks["hasHide"] and dlg_checks["hasDel"]


@pytest.mark.gui
def test_t1_f11_02_account_dialog_named_portfolio_for_investment_accounts_only(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T1-F11-02: Named Portfolio select in #account-add-dialog saves on taxable and hides on checking."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    st_p, sec = api_json(e2e_live_server.base_url, "POST", "/api/portfolios", {"name": "Satellite Core"})
    assert st_p in (200, 201)

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    cdp_browser.navigate_tab("accounts")
    click_add_account_button(cdp_browser)
    cdp_browser.wait_for("document.getElementById('account-add-dialog').open === true", desc="account add open")

    cdp_browser.set_value("#acct-add-type", "checking")
    checking_vis = cdp_browser.eval_js(
        """(() => {
            const sel = document.querySelector('#account-add-dialog select[name="portfolio_id"]');
            if (!sel) return false;
            const wrap = sel.closest('.form-field') || sel;
            return !wrap.hidden && getComputedStyle(wrap).display !== 'none';
        })()"""
    )
    assert not checking_vis, "Named Portfolio selector should be hidden for checking accounts"

    cdp_browser.set_value("#acct-add-type", "taxable")
    taxable_vis = cdp_browser.eval_js(
        """(() => {
            const sel = document.querySelector('#account-add-dialog select[name="portfolio_id"]');
            if (!sel) return false;
            const wrap = sel.closest('.form-field') || sel;
            return !wrap.hidden && getComputedStyle(wrap).display !== 'none';
        })()"""
    )
    assert taxable_vis, "Named Portfolio selector should be visible for taxable investment accounts"
    cdp_browser.set_value("#acct-add-name", "E2E Taxable Sat")
    cdp_browser.set_value('#account-add-dialog select[name="portfolio_id"]', sec["id"])
    cdp_browser.click("#btn-submit-account-dialog")
    cdp_browser.wait_for("!document.getElementById('account-add-dialog').open", desc="account dialog closed")

    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    created = next(a for a in accts if a["name"] == "E2E Taxable Sat")
    assert created["portfolio_id"] == sec["id"]


@pytest.mark.gui
def test_t1_f11_03_register_toolbar_unified_and_legacy_controls_removed(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F11-03: .register-toolbar houses all register controls; #btn-load-older-entries & count badge absent."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    cdp_browser.navigate_tab("accounts")

    tb = cdp_browser.eval_js(
        """(() => {
            const bar = document.querySelector('.register-toolbar');
            if (!bar) return null;
            const maxInp = bar.querySelector('input[type="number"]');
            const txt = bar.innerText;
            return {
                hasLegacyLoadOlder: Boolean(document.getElementById('btn-load-older-entries')),
                hasLegacyCountBadge: Boolean(document.getElementById('register-loaded-count-badge')),
                dateInputs: bar.querySelectorAll('input[type="date"]').length,
                has1Y: txt.includes('1Y'),
                hasYTD: txt.includes('YTD'),
                hasAll: txt.includes('All'),
                maxRowsVal: maxInp ? maxInp.value : null,
                maxRowsMin: maxInp ? maxInp.min : null,
                maxRowsMax: maxInp ? maxInp.max : null,
                selectCount: bar.querySelectorAll('select').length,
                hasSearch: Boolean(bar.querySelector('input[type="search"], input[type="text"]')),
            };
        })()"""
    )
    assert tb is not None
    assert not tb["hasLegacyLoadOlder"]
    assert not tb["hasLegacyCountBadge"]
    assert tb["dateInputs"] == 2
    assert tb["has1Y"] and tb["hasYTD"] and tb["hasAll"]
    assert tb["maxRowsVal"] == "50" and tb["maxRowsMin"] == "25" and tb["maxRowsMax"] == "5000"
    assert tb["selectCount"] >= 2
    assert tb["hasSearch"]


@pytest.mark.gui
def test_t1_f11_04_merged_transaction_dialog_adapts_by_account_type(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F11-04: Single merged #transaction-add-dialog adapts entry types to account type; Buy/Sell button gone."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    cdp_browser.navigate_tab("accounts")

    legacy_buy_btns = cdp_browser.eval_js("document.querySelectorAll('[data-open-tx-mode=\"buy\"]').length")
    assert legacy_buy_btns == 0

    add_btn = cdp_browser.eval_js(
        """(() => {
            const b = Array.from(document.querySelectorAll('#dashboard-grid button'))
                .find(x => /add entry/i.test(x.textContent));
            if (!b) return null;
            b.setAttribute('data-e2e-add-tx', '1');
            return '[data-e2e-add-tx="1"]';
        })()"""
    )
    assert add_btn is not None
    cdp_browser.click(add_btn)
    cdp_browser.wait_for("document.getElementById('transaction-add-dialog').open === true", desc="tx dialog open")

    _, accts = api_json(e2e_live_server.base_url, "GET", "/api/accounts")
    checking = next(a for a in accts if a["account_type"] == "checking")
    taxable = next(a for a in accts if a["account_type"] == "taxable")

    cdp_browser.set_value("#tx-add-account", str(checking["id"]))
    chk_opts = cdp_browser.eval_js(
        "Array.from(document.querySelectorAll('#tx-add-type option')).filter(o => !o.hidden && !o.disabled).map(o => o.value)"
    )
    assert "buy" not in chk_opts

    cdp_browser.set_value("#tx-add-account", str(taxable["id"]))
    inv_opts = cdp_browser.eval_js(
        "Array.from(document.querySelectorAll('#tx-add-type option')).filter(o => !o.hidden && !o.disabled).map(o => o.value)"
    )
    assert "buy" in inv_opts and "sell" in inv_opts


@pytest.mark.gui
def test_t1_f11_05_delete_entry_inside_edit_dialog_confirms_via_modal(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F11-05: Delete entry lives inside Edit mode of #transaction-add-dialog and uses #confirm-delete-dialog."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/")
    cdp_browser.navigate_tab("accounts")

    assert cdp_browser.eval_js("document.querySelectorAll('#register-tx-tbody [data-delete-tx]').length") == 0
    _, txs_before = api_json(e2e_live_server.base_url, "GET", "/api/transactions?limit=250")
    count_before = int(txs_before["total_count"])
    assert count_before >= 1

    edit_btn = cdp_browser.eval_js(
        """(() => {
            const b = document.querySelector('#register-tx-tbody [data-edit-tx], #register-tx-tbody button');
            if (!b) return null;
            b.setAttribute('data-e2e-edit-tx', '1');
            return '[data-e2e-edit-tx="1"]';
        })()"""
    )
    assert edit_btn is not None
    cdp_browser.click(edit_btn)
    cdp_browser.wait_for("document.getElementById('transaction-add-dialog').open === true", desc="tx edit open")

    del_sel = cdp_browser.eval_js(
        """(() => {
            const b = Array.from(document.querySelectorAll('#transaction-add-dialog button'))
                .find(x => /delete entry/i.test(x.textContent));
            if (!b) return null;
            b.setAttribute('data-e2e-del-tx', '1');
            return '[data-e2e-del-tx="1"]';
        })()"""
    )
    assert del_sel is not None
    cdp_browser.click(del_sel)
    cdp_browser.wait_for("document.getElementById('confirm-delete-dialog').open === true", desc="confirm delete open")
    has_autofocus_cancel = cdp_browser.eval_js(
        "Boolean(document.querySelector('#confirm-delete-dialog button[autofocus]'))"
    )
    assert has_autofocus_cancel

    # Cancel preserves the entry
    cdp_browser.click("#confirm-delete-dialog button[autofocus]")
    cdp_browser.wait_for("!document.getElementById('confirm-delete-dialog').open", desc="confirm cancel closed")
    _, txs_after_cancel = api_json(e2e_live_server.base_url, "GET", "/api/transactions?limit=250")
    assert int(txs_after_cancel["total_count"]) == count_before

    # Confirm Delete removes the entry
    cdp_browser.click(del_sel)
    cdp_browser.wait_for("document.getElementById('confirm-delete-dialog').open === true", desc="confirm delete reopen")
    cdp_browser.click("#btn-confirm-delete-entity, #confirm-delete-dialog button[value='delete'], #confirm-delete-dialog .btn-danger")
    cdp_browser.wait_for("!document.getElementById('confirm-delete-dialog').open", desc="confirm delete closed")
    cdp_browser.wait_for("!document.getElementById('transaction-add-dialog').open", desc="tx edit closed after delete")
    _, txs_after_del = api_json(e2e_live_server.base_url, "GET", "/api/transactions?limit=250")
    assert int(txs_after_del["total_count"]) == count_before - 1


# ---------------------------------------------------------------------------
# F12: Portfolios Tab UI (Market Strip, Highlights, 3-Panel Sync, Builder)
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t1_f12_01_portfolios_market_strip_and_sparklines(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F12-01: Portfolios renders Market & Holdings Today with 5 tickers, SVG sparklines, and Today's +/-."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    strip = cdp_browser.eval_js(
        """(() => {
            const txt = document.getElementById('dashboard-grid').innerText;
            const svgs = document.querySelectorAll('#dashboard-grid [data-market-strip] svg, #dashboard-grid .market-strip svg');
            return {
                hasHeading: txt.includes('Market & Holdings Today'),
                hasTickers: ['DIA', 'SPY', 'QQQ', '^IRX', '^TNX'].every(t => txt.includes(t)),
                svgCount: svgs.length,
                hasTodayDelta: /Today/i.test(txt) && /Unrealized/i.test(txt),
            };
        })()"""
    )
    assert strip["hasHeading"] and strip["hasTickers"] and strip["hasTodayDelta"]
    assert strip["svgCount"] >= 5


@pytest.mark.gui
def test_t1_f12_03_portfolios_3panel_sync_chart_zoom_fetches_backtest(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F12-03: 3-panel Plotly syncs x-range; 3Y pill calls /api/portfolio/backtest and updates metrics table."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    chart_sel = cdp_browser.eval_js(
        """(() => {
            const c = document.querySelector('#dashboard-grid .js-plotly-plot');
            return c && c.id ? '#' + c.id : null;
        })()"""
    )
    assert chart_sel is not None
    cdp_browser.wait_for_plotly_mounted(chart_sel)
    before_state = cdp_browser.get_plotly_state(chart_sel)
    assert before_state["yaxisType"] == "log"
    assert before_state["traceCount"] >= 3

    btn_3y = cdp_browser.eval_js(
        """(() => {
            const b = Array.from(document.querySelectorAll('#dashboard-grid button')).find(x => x.textContent.trim() === '3Y');
            if (!b) return null;
            b.setAttribute('data-e2e-3y', '1');
            return '[data-e2e-3y="1"]';
        })()"""
    )
    assert btn_3y is not None
    cdp_browser.clear_fetch_log()
    cdp_browser.click(btn_3y)
    cdp_browser.wait_for(
        "(window.__wcFetchHistory || []).some(f => f.url.includes('/api/portfolio/backtest'))",
        timeout_s=10.0,
        desc="3Y pill /api/portfolio/backtest fetch",
    )
    cdp_browser.wait_idle()
    fetches = cdp_browser.get_fetch_log()
    assert any("/api/portfolio/backtest" in f["url"] for f in fetches)
    grid_txt = cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")
    assert "CAGR" in grid_txt and "Worst Drop" in grid_txt
    metrics_rows = cdp_browser.eval_js("document.querySelectorAll('#portfolio-metrics-tbody tr').length")
    assert metrics_rows >= 1


@pytest.mark.gui
def test_t1_f12_04_portfolios_multi_portfolio_comparison_and_positions(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F12-04: Multi-portfolio selector & comparison, read-only Positions w/ Today's +/-, and drift table render."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    st_p, _ = api_json(e2e_live_server.base_url, "POST", "/api/portfolios", {"name": "Income Bucket"})
    assert st_p in (200, 201)

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")
    ui = cdp_browser.eval_js(
        """(() => {
            const g = document.getElementById('dashboard-grid');
            const txt = g.innerText;
            const buySellBtns = Array.from(g.querySelectorAll('button')).filter(b => /^(Buy|Sell)$/i.test(b.textContent.trim()));
            return {
                hasIncomeBucket: txt.includes('Income Bucket'),
                hasPositionsHeading: txt.includes('Current Investment Positions'),
                hasDriftHeading: /Target Strategy vs/i.test(txt),
                buySellCount: buySellBtns.length,
            };
        })()"""
    )
    assert ui["hasIncomeBucket"] and ui["hasPositionsHeading"] and ui["hasDriftHeading"]
    assert ui["buySellCount"] == 0


@pytest.mark.gui
def test_t1_f12_05_portfolios_collapsible_builder_optgroup_auto_loads(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F12-05: Collapsible <details> builder <optgroup> select loads sleeves on change; Load preset absent."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#portfolios")

    assert cdp_browser.eval_js("Boolean(document.getElementById('btn-apply-strategy-preset'))") is False
    builder_sel = cdp_browser.eval_js(
        """(() => {
            const det = document.getElementById('portfolio-strategy-accordion');
            if (!det || !det.querySelector('#strategy-selector-select optgroup')) return null;
            return '#portfolio-strategy-accordion';
        })()"""
    )
    assert builder_sel is not None
    cdp_browser.click(f"{builder_sel} > summary")
    cdp_browser.wait_for(f"document.querySelector({json.dumps(builder_sel)}).open === true", desc="builder open")
    cdp_browser.set_value("#strategy-selector-select", "preset:permanent_portfolio_mma")
    cdp_browser.wait_for(
        "document.querySelectorAll('#portfolio-strategy-accordion [data-sleeve-field=\"ticker\"]').length === 4",
        desc="4 sleeves rendered",
    )
    sleeves_count = cdp_browser.eval_js(
        "document.querySelectorAll('#portfolio-strategy-accordion [data-sleeve-field=\"ticker\"]').length"
    )
    assert sleeves_count == 4


# ---------------------------------------------------------------------------
# F13: Projections Tab Overhaul (1+2 Mosaic, Scorecard, SWR > 72t, CapEx Modal)
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t1_f13_01_projections_stage_stepper_headline_and_toolbar(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F13-01: Projections renders Stage Stepper, age-free 1-line headline, and 6-item controls toolbar."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    bar = cdp_browser.eval_js(
        """(() => ({
            hasBasis: Boolean(document.getElementById('retirement-basis-select')),
            hasHaircut: Boolean(document.getElementById('haircut-select')),
            hasSorr: Boolean(document.getElementById('sorr-shock-select')),
            hasScale: Boolean(
                document.querySelector('#projections-controls-toolbar [data-proj-scale="log"]') &&
                document.querySelector('#projections-controls-toolbar [data-proj-scale="linear"]')
            ),
            hasRedundantDollarsPills: Boolean(document.querySelector('[data-proj-dollars]')),
            hasRedundantStage4Cola: Boolean(document.getElementById('stage4-ss-cola-select')),
            hasPopover: Boolean(document.querySelector('#dashboard-grid [popovertarget]')),
            hasAssumedBox: document.getElementById('dashboard-grid').innerText.includes('Assumed Return Input'),
            text: document.getElementById('dashboard-grid').innerText,
        }))()"""
    )
    assert bar["hasBasis"] and bar["hasHaircut"] and bar["hasSorr"] and bar["hasScale"]
    assert not bar["hasRedundantDollarsPills"]
    assert not bar["hasRedundantStage4Cola"]
    assert bar["hasPopover"]
    assert not bar["hasAssumedBox"]
    assert_age_free_stage_titles(bar["text"], context="T1-F13-01")


@pytest.mark.gui
def test_t1_f13_02_projections_1_plus_2_plotly_mosaic(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F13-02: Projections renders 1+2 cross-linked Plotly mosaic with Log default and per-chart legends."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    plots = cdp_browser.eval_js(
        """Array.from(document.querySelectorAll('#dashboard-grid .js-plotly-plot')).map((p, i) => {
            if (!p.id) p.setAttribute('data-e2e-proj-plot', String(i));
            return p.id ? '#' + p.id : `[data-e2e-proj-plot="${i}"]`;
        })"""
    )
    assert len(plots) >= 3
    for psel in plots[:3]:
        cdp_browser.wait_for_plotly_mounted(psel)
    top_state = cdp_browser.get_plotly_state(plots[0])
    assert top_state["yaxisType"] == "log"


@pytest.mark.gui
def test_t1_f13_03_projections_4col_scorecard_and_nominal_toggle(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F13-03: 4-column Comparative Scorecard Table updates when switching Settings Real -> Nominal."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    score_before = cdp_browser.eval_js(
        """(() => {
            const tbl = document.querySelector('#dashboard-grid [data-scorecard-table], #dashboard-grid table.scorecard-table');
            if (!tbl) return null;
            return {
                cols: tbl.querySelectorAll('thead th').length,
                text: tbl.innerText,
            };
        })()"""
    )
    assert score_before is not None and score_before["cols"] == 4

    cdp_browser.navigate_tab("settings")
    cdp_browser.set_value("#prof-dollars-mode", "nominal")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="Settings auto-saved nominal dollars mode",
    )
    cdp_browser.navigate_tab("projections")
    cdp_browser.wait_for(
        "(document.getElementById('dashboard-grid')?.innerText || '').includes('Future Nominal $')",
        desc="Projections updated to Future Nominal $",
    )
    score_after = cdp_browser.eval_js(
        "document.querySelector('#dashboard-grid [data-scorecard-table], #dashboard-grid table.scorecard-table')?.innerText"
    )
    assert score_after != score_before["text"]


@pytest.mark.gui
def test_t1_f13_03b_stage1_two_panel_time_to_fi_and_settings_form_alignment(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T1-F13-03b: Stage 1 2-panel Time-to-FI cone + histogram layout, Settings #prof-swr-hint, and .form-field label proximity."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "young_accumulator")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    cdp_browser.wait_for_plotly_mounted("#accum-wealth-cone-chart")
    cdp_browser.wait_for_plotly_mounted("#accum-fi-hist-chart")

    desktop_layout = cdp_browser.eval_js(
        """(() => {
            const cone = document.getElementById('accum-wealth-cone-chart');
            const hist = document.getElementById('accum-fi-hist-chart');
            const cr = cone.getBoundingClientRect();
            const hr = hist.getBoundingClientRect();
            const coneData = cone._fullData || cone.data || [];
            const hasTarget = coneData.some((t) => String(t.name || '').startsWith('Target FI:'));
            return {
                sideBySide: hr.left >= cr.right - 2,
                hasTarget,
                yaxisType: cone._fullLayout?.yaxis?.type,
            };
        })()"""
    )
    assert desktop_layout["sideBySide"] is True
    assert desktop_layout["hasTarget"] is True
    assert desktop_layout["yaxisType"] == "log"

    cdp_browser.click('#projections-controls-toolbar [data-proj-scale="linear"]')
    cdp_browser.wait_for(
        "document.getElementById('accum-wealth-cone-chart')?._fullLayout?.yaxis?.type === 'linear'",
        desc="Accumulation cone switched to linear scale",
    )

    cdp_browser.set_viewport(MOBILE_VIEWPORT)
    mobile_layout = cdp_browser.eval_js(
        """(() => {
            const cr = document.getElementById('accum-wealth-cone-chart').getBoundingClientRect();
            const hr = document.getElementById('accum-fi-hist-chart').getBoundingClientRect();
            return {
                stacked: hr.top >= cr.bottom - 2,
                overflow: document.documentElement.scrollWidth - window.innerWidth,
            };
        })()"""
    )
    assert mobile_layout["stacked"] is True
    assert mobile_layout["overflow"] <= 0

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.navigate_tab("settings")
    form_check = cdp_browser.eval_js(
        """(() => {
            const swrField = document.getElementById('prof-swr').closest('.form-field');
            const labelRect = swrField.querySelector('label').getBoundingClientRect();
            const inputRect = document.getElementById('prof-swr').getBoundingClientRect();
            return {
                alignContent: getComputedStyle(swrField).alignContent,
                labelGapPx: Math.round(inputRect.top - labelRect.bottom),
                initialHint: document.getElementById('prof-swr-hint').textContent,
            };
        })()"""
    )
    assert form_check["alignContent"] == "start"
    assert 0 <= form_check["labelGapPx"] <= 10
    assert "Target FI nest egg:" in form_check["initialHint"]

    cdp_browser.set_value("#prof-swr", "2.5")
    hint_after = cdp_browser.eval_js("document.getElementById('prof-swr-hint').textContent")
    assert "40.0×" in hint_after and hint_after != form_check["initialHint"]

    # Enable Person 2 and verify side-by-side desktop alignment + matching 10-field order across Person 1 & Person 2
    if not cdp_browser.eval_js("Boolean(document.getElementById('prof-has-partner')?.checked)"):
        cdp_browser.click("#prof-has-partner")
    cdp_browser.wait_for(
        "getComputedStyle(document.getElementById('person-2-fields-grid')).display !== 'none'",
        desc="Person 2 grid visible on desktop",
    )
    people_align = cdp_browser.eval_js(
        """(() => {
            const pairedIds = [
                ['prof-p1-name', 'prof-p2-name'],
                ['prof-birth-year', 'prof-spouse-birth-year'],
                ['prof-is-retired', 'prof-spouse-is-retired'],
                ['prof-ret-age', 'prof-spouse-ret-age'],
                ['prof-end-age', 'prof-spouse-end-age'],
                ['prof-ss-fra', 'prof-spouse-ss-fra'],
                ['prof-ss-age', 'prof-spouse-ss-age'],
                ['prof-pension', 'prof-spouse-pension'],
                ['prof-pension-start', 'prof-spouse-pension-start'],
                ['prof-pension-end', 'prof-spouse-pension-end'],
            ];
            const pairDeltaY = pairedIds.map(([id1, id2]) => {
                const r1 = document.getElementById(id1).getBoundingClientRect();
                const r2 = document.getElementById(id2).getBoundingClientRect();
                return {
                    pair: `${id1}:${id2}`,
                    h1: Math.round(r1.height),
                    h2: Math.round(r2.height),
                    sideBySide: r2.left > r1.right,
                    dy: Math.abs(Math.round(r1.top - r2.top)),
                };
            });
            const jointRect = document.getElementById('prof-joint-pay-share').getBoundingClientRect();
            const p2PenEndRect = document.getElementById('prof-spouse-pension-end').getBoundingClientRect();
            return {
                subheaderDisplay: getComputedStyle(document.querySelector('.person-card-subheader')).display,
                pairDeltaY,
                jointBelowPensionEnd: jointRect.height > 0 && jointRect.top >= p2PenEndRect.bottom,
            };
        })()"""
    )
    assert people_align["subheaderDisplay"] == "flex"
    assert people_align["jointBelowPensionEnd"] is True
    for item in people_align["pairDeltaY"]:
        assert item["h1"] > 0 and item["h2"] > 0 and item["sideBySide"] is True, f"Expected visible side-by-side pair: {item}"
        assert item["dy"] <= 12, f"Desktop Person 1 vs Person 2 input vertical misalignment on {item['pair']}: {item}"

    cdp_browser.set_viewport(MOBILE_VIEWPORT)
    assert cdp_browser.eval_js("getComputedStyle(document.querySelector('.person-card-subheader')).display === 'none'")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)


@pytest.mark.gui
def test_t1_f13_04_projections_swr_matrix_above_collapsed_72t_accordion(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F13-04: SWR Matrix renders above Rule 72(t) <details class='eb-accordion'> (collapsed by default)."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    pos = cdp_browser.eval_js(
        """(() => {
            const swr = Array.from(document.querySelectorAll('#dashboard-grid h2, #dashboard-grid h3'))
                .find(h => /Safe Withdrawal Rate Matrix/i.test(h.textContent));
            const sepp = Array.from(document.querySelectorAll('#dashboard-grid details.eb-accordion'))
                .find(d => /72\\(t\\)/i.test(d.innerText));
            if (!swr || !sepp) return null;
            return {
                swrTop: swr.getBoundingClientRect().top,
                seppTop: sepp.getBoundingClientRect().top,
                seppOpen: Boolean(sepp.open),
            };
        })()"""
    )
    assert pos is not None
    assert pos["swrTop"] < pos["seppTop"]
    assert pos["seppOpen"] is False


@pytest.mark.gui
def test_t1_f13_05_projections_capex_accordion_and_add_modal(
    e2e_live_server, empty_db_path, cdp_browser: CdpBrowser
):
    """T1-F13-05: Big Purchases compact accordion + modal adds item and updates normalized run-rate."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cf_before = compute_register_cash_flow_telemetry(db_path=empty_db_path)

    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#projections")
    capex_acc = cdp_browser.eval_js(
        """(() => {
            const det = Array.from(document.querySelectorAll('#dashboard-grid details.eb-accordion'))
                .find(d => /Big Purchases/i.test(d.innerText));
            if (!det) return null;
            det.setAttribute('data-e2e-capex-acc', '1');
            return '[data-e2e-capex-acc="1"]';
        })()"""
    )
    assert capex_acc is not None
    if not cdp_browser.eval_js(f"Boolean(document.querySelector({json.dumps(capex_acc)}).open)"):
        cdp_browser.click(f"{capex_acc} > summary")
        cdp_browser.wait_for(f"document.querySelector({json.dumps(capex_acc)}).open === true", desc="capex open")

    add_capex_btn = cdp_browser.eval_js(
        f"""(() => {{
            const b = Array.from(document.querySelector({json.dumps(capex_acc)}).querySelectorAll('button'))
                .find(x => /add/i.test(x.textContent));
            if (!b) return null;
            b.setAttribute('data-e2e-add-capex', '1');
            return '[data-e2e-add-capex="1"]';
        }})()"""
    )
    assert add_capex_btn is not None
    cdp_browser.click(add_capex_btn)
    cdp_browser.wait_for("Boolean(document.querySelector('dialog[open]'))", desc="capex dialog open")

    cdp_browser.set_value("dialog[open] input[name='name']", "E2E Furnace")
    cdp_browser.set_value("dialog[open] input[name='cost']", "-10000")
    if cdp_browser.eval_js("Boolean(document.querySelector('dialog[open] input[name=\"start_year\"]'))"):
        cdp_browser.set_value("dialog[open] input[name='start_year']", relative_date(0)[:4])
    cdp_browser.set_value("dialog[open] input[name='recurrence_years']", "10")
    cdp_browser.click("dialog[open] button[type='submit']")
    cdp_browser.wait_for("!document.querySelector('dialog[open]')", desc="capex dialog closed")

    st_cap, capex_items = api_json(e2e_live_server.base_url, "GET", "/api/capex")
    assert st_cap == 200
    assert any(it["name"] == "E2E Furnace" for it in capex_items)
    cf_after = compute_register_cash_flow_telemetry(db_path=empty_db_path)
    gt_rr = calculate_normalized_run_rate(
        cf_after["core_annual_spend"],
        cf_after["essential_spend"],
        cf_after["discretionary_spend"],
        list_capex_items(db_path=empty_db_path),
    )
    assert cf_after["true_normalized_annual_run_rate"] == pytest.approx(
        cf_before["true_normalized_annual_run_rate"] + 1000.0, abs=0.05
    )
    assert cf_after["true_normalized_annual_run_rate"] == pytest.approx(
        gt_rr["true_normalized_annual_run_rate"], abs=0.05
    )
    assert "E2E Furnace" in cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")


# ---------------------------------------------------------------------------
# F14: Settings Tab Overhaul, tracked_market_tickers, Unified Categories & Sticky Bar
# ---------------------------------------------------------------------------


@pytest.mark.gui
def test_t1_f14_02_unified_category_editor_synced_across_overview_and_settings(
    e2e_live_server, cdp_browser: CdpBrowser
):
    """T1-F14-02: Category & Budget Caps editors across Overview and Settings edit the same category_rules."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")
    cdp_browser.set_value("#new-category-name-input", "e2e_hobbies")
    cdp_browser.set_value("#new-category-tier-select", "discretionary")
    cdp_browser.set_value("#new-category-cap-input", "2400")
    cdp_browser.click("#btn-add-category-rule")
    cdp_browser.wait_for(
        "Boolean(document.querySelector('[data-settings-cat-row=\"e2e_hobbies\"]'))",
        desc="e2e_hobbies category row saved",
    )

    cdp_browser.navigate_tab("overview")
    cat_btn = cdp_browser.eval_js(
        """(() => {
            const b = document.querySelector('#dashboard-grid button[data-open-category-rules="true"]');
            if (!b) return null;
            b.setAttribute('data-e2e-cats', '1');
            return '[data-e2e-cats="1"]';
        })()"""
    )
    assert cat_btn is not None
    cdp_browser.click(cat_btn)
    cdp_browser.wait_for("document.getElementById('category-rules-dialog').open === true", desc="category dialog open")
    dlg_txt = cdp_browser.eval_js("document.getElementById('category-rules-dialog').innerText")
    assert "e2e_hobbies" in dlg_txt.lower() or "e2e hobbies" in dlg_txt.lower()


@pytest.mark.gui
def test_t1_f14_03_settings_conditionally_tucks_inactive_fields(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F14-03: Inactive profile fieldsets/fields tuck when !has_partner, is_retired=1, retirement_spend_mode=match_current, and >=12m register."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "young_accumulator")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")
    p2_hidden = cdp_browser.eval_js(
        "getComputedStyle(document.getElementById('person-2-fields-grid')).display === 'none'"
    )
    assert p2_hidden is True

    load_sample_via_http(e2e_live_server.base_url, "early_retiree")
    cdp_browser.goto("/#settings", reload=True)
    ret_state = cdp_browser.eval_js(
        """(() => {
            const plannedEl = document.getElementById('prof-planned-retirement-spend-wrap');
            const retAgeEl = document.getElementById('prof-ret-age-wrap');
            const startAccEl = document.getElementById('starting-estimates-accordion');
            const startEstEl = document.getElementById('starting-estimates-fieldset');
            return {
                plannedVisible: Boolean(plannedEl && getComputedStyle(plannedEl).display !== 'none'),
                plannedDisabled: Boolean(document.getElementById('prof-planned-retirement-spend')?.disabled),
                retAgeVisible: Boolean(retAgeEl && getComputedStyle(retAgeEl).display !== 'none'),
                retAgeDisabled: Boolean(document.getElementById('prof-ret-age')?.disabled),
                startingAccVisible: Boolean(startAccEl && getComputedStyle(startAccEl).display !== 'none'),
                startingAccOpen: Boolean(startAccEl && startAccEl.open),
                startingFsHidden: Boolean(startEstEl && startEstEl.hidden),
            };
        })()"""
    )
    assert ret_state["plannedVisible"] is True
    assert ret_state["plannedDisabled"] is True
    assert ret_state["retAgeVisible"] is True
    assert ret_state["retAgeDisabled"] is True
    assert ret_state["startingAccVisible"] is True
    assert ret_state["startingAccOpen"] is False
    assert ret_state["startingFsHidden"] is False


@pytest.mark.gui
def test_t1_f14_04_settings_auto_saves_on_entry_without_manual_save_buttons(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F14-04: Settings auto-saves on field change with zero manual Save/Reset buttons and defers dashboard recalculation until tab exit."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")

    init_state = cdp_browser.eval_js(
        """(() => ({
            hasSaveBtn: Boolean(document.getElementById('btn-save-profile')),
            hasResetBtn: Boolean(document.getElementById('btn-reset-profile-form')),
            hasStickyBar: Boolean(document.getElementById('profile-sticky-save-bar')),
            statusText: document.getElementById('profile-save-status')?.textContent || '',
            appBarBtnText: document.getElementById('btn-app-freshness')?.textContent || '',
        }))()"""
    )
    assert init_state["hasSaveBtn"] is False
    assert init_state["hasResetBtn"] is False
    assert init_state["hasStickyBar"] is False
    assert init_state["statusText"] == "Saved automatically"
    assert init_state["appBarBtnText"] == "Data status"

    cdp_browser.clear_fetch_log()
    cdp_browser.set_value("#prof-swr", "4.25")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="Settings auto-saved SWR on change",
    )
    fetches_on_settings = cdp_browser.get_fetch_log()
    assert any("/api/profile" in f["url"] for f in fetches_on_settings)
    assert not any("/api/dashboard" in f["url"] for f in fetches_on_settings)
    _, prof = api_json(e2e_live_server.base_url, "GET", "/api/profile")
    assert float(prof["swr_target_pct"]) == pytest.approx(4.25, abs=1e-4)


@pytest.mark.gui
def test_t1_f14_05_settings_deferred_recalculation_runs_once_on_tab_exit(e2e_live_server, cdp_browser: CdpBrowser):
    """T1-F14-05: Editing multiple Settings fields triggers 0 dashboard recalculations while on Settings and 1 recalculation on leaving Settings."""
    from tests.e2e._helpers import load_sample_via_http

    load_sample_via_http(e2e_live_server.base_url, "demo")
    cdp_browser.set_viewport(DESKTOP_VIEWPORT)
    cdp_browser.goto("/#settings")
    cdp_browser.clear_fetch_log()

    cdp_browser.set_value("#prof-swr", "3.5")
    cdp_browser.set_value("#prof-dollars-mode", "nominal")
    cdp_browser.wait_for(
        "document.getElementById('profile-save-status')?.textContent === 'Saved · Projections update when you leave Settings'",
        desc="Multiple Settings edits auto-saved",
    )
    dash_while_editing = [f for f in cdp_browser.get_fetch_log() if "/api/dashboard" in f["url"]]
    assert len(dash_while_editing) == 0

    cdp_browser.navigate_tab("projections")
    dash_after_exit = [f for f in cdp_browser.get_fetch_log() if "/api/dashboard" in f["url"]]
    assert len(dash_after_exit) == 1
    assert "Future Nominal $" in cdp_browser.eval_js("document.getElementById('dashboard-grid').innerText")

