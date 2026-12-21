"""
Reusable opaque-box E2E helpers, HTTP/API wrappers, ground-truth financial/CapEx oracles,
and resilient DOM selectors for Ebenezer Money Tiers 1-4.
"""

from datetime import date, timedelta
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import urllib.error
import urllib.request

from fastapi.testclient import TestClient

from sample_fixtures import fixture_path, shift_sample_dates
from ebenezer.config import APP_TABS
from ebenezer.database import (
    get_db_connection,
)
from ebenezer.finance.core import (
    calculate_annualized_volatility,
    calculate_cagr,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_time_in_market,
)
from ebenezer.finance.portfolio_engine import evaluate_portfolio_vs_alternatives
from ebenezer.market_data import ensure_market_data_seeded

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

FORBIDDEN_JARGON_TERMS = (
    "telemetry",
    "lumpy",
    "statutory",
    "decumulation",
    "waterfall",
    "capex",
    "simple moving average",
)

AGE_FREE_STAGE_TITLES = (
    "Accumulation",
    "Pre-Retirement Transition",
    "Early Retirement",
    "Medicare & Conversion Window",
    "Required Distribution Phase",
)

BANNED_STYLE_WORDS = (
    "research-grade",
    "market regime",
    "deep-dive",
    "simple moving average",
)


def relative_date(days_delta: int = 0) -> str:
    return (date.today() + timedelta(days=days_delta)).isoformat()


def months_ago_iso(months: int = 12, ref: Optional[date] = None) -> str:
    ref_dt = ref or date.today()
    y = ref_dt.year
    m = ref_dt.month - months
    while m <= 0:
        m += 12
        y -= 1
    day = min(ref_dt.day, 28)
    return date(y, m, day).isoformat()


def api_json(
    target: Union[TestClient, str],
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Any]:
    """Executes an HTTP JSON call against either a TestClient or a live base_url."""
    if isinstance(target, TestClient):
        fn = getattr(target, method.lower())
        resp = fn(path, json=body) if body is not None else fn(path)
        try:
            payload = resp.json()
        except Exception:
            payload = resp.text
        return resp.status_code, payload

    url = f"{str(target).rstrip('/')}/{path.lstrip('/')}"
    data_bytes = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data_bytes, method=method.upper(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=45.0) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(raw)
        except Exception:
            return err.code, raw


def load_sample_via_http(
    target: Union[TestClient, str],
    name: str,
    *,
    shift_dates: bool = True,
) -> Dict[str, Any]:
    """Reads a committed sample JSON fixture and imports it via POST /api/backup/import."""
    raw = json.loads(fixture_path(name).read_text(encoding="utf-8"))
    if shift_dates:
        raw = shift_sample_dates(raw)
    status, payload = api_json(target, "POST", "/api/backup/import", raw)
    assert status == 200, f"POST /api/backup/import failed for {name}: {status} {payload}"
    return payload


def seed_latest_bar_signal_flip(
    db_path: Path,
    *,
    ticker: str = "SPY",
    rule: str = "MA",
    target_partial_mma: bool = False,
) -> Tuple[float, float]:
    """
    Adjusts the last bars of `ticker` in the isolated sandbox `market_prices` table
    so that the latest bar causes a real `t + 1` trend signal transition (`prev_signal != latest_signal`)
    under `MA`, `SMA`, or `MMA`.
    Returns `(prev_signal, latest_signal)` verified through `evaluate_portfolio_vs_alternatives`.
    """
    ensure_market_data_seeded(db_path=db_path, extra_tickers=[ticker])
    with get_db_connection(db_path=db_path, write=False) as conn:
        rows = conn.execute(
            """
            SELECT price_date, open_price, close_price, adj_close, rf_rate
            FROM market_prices
            WHERE ticker = ?
            ORDER BY price_date ASC
            """,
            (ticker,),
        ).fetchall()
    assert len(rows) >= 260, f"Need >= 260 bars for {ticker}, got {len(rows)}"

    # Ensure prior 30 bars are steadily rising so status on bar n-1 is invested (1.0),
    # then adjust the very last bar (n-1) to trigger a trailing stop / trend exit.
    recent_anchor = float(rows[-35]["adj_close"])
    with get_db_connection(db_path=db_path, write=True) as conn:
        for offset, r in enumerate(rows[-31:-1], start=1):
            p = round(recent_anchor * (1.0 + 0.004 * offset), 4)
            conn.execute(
                "UPDATE market_prices SET open_price=?, close_price=?, adj_close=? WHERE ticker=? AND price_date=?",
                (p, p, p, ticker, r["price_date"]),
            )
        peak_p = recent_anchor * (1.0 + 0.004 * 30)
        last_dt = rows[-1]["price_date"]
        if target_partial_mma and rule.upper() == "MMA":
            # Try factors between 0.96 down to 0.70 until MMA produces a partial (e.g. ~0.67 or ~0.33) flip
            chosen = False
            for factor in (0.95, 0.92, 0.89, 0.86, 0.83, 0.80, 0.75):
                drop_p = round(peak_p * factor, 4)
                conn.execute(
                    "UPDATE market_prices SET open_price=?, close_price=?, adj_close=? WHERE ticker=? AND price_date=?",
                    (round(peak_p * 0.999, 4), drop_p, drop_p, ticker, last_dt),
                )
                conn.commit()
                comp_try = evaluate_portfolio_vs_alternatives(
                    actual_weights={ticker: 1.0},
                    trend_rule=rule,
                    target_sleeves=[{"ticker": ticker, "target_weight_pct": 100.0, "trend_rule": rule}],
                    db_path=db_path,
                )
                r0 = comp_try["allocation_drift"]["rows"][0]
                ls = float(r0["latest_signal"])
                if 0.0 < ls < 0.99:
                    chosen = True
                    break
            if not chosen:
                drop_p = round(peak_p * 0.50, 4)
                conn.execute(
                    "UPDATE market_prices SET open_price=?, close_price=?, adj_close=? WHERE ticker=? AND price_date=?",
                    (round(peak_p * 0.999, 4), drop_p, drop_p, ticker, last_dt),
                )
        else:
            drop_p = round(peak_p * 0.50, 4)
            conn.execute(
                "UPDATE market_prices SET open_price=?, close_price=?, adj_close=? WHERE ticker=? AND price_date=?",
                (round(peak_p * 0.999, 4), drop_p, drop_p, ticker, last_dt),
            )

    comp = evaluate_portfolio_vs_alternatives(
        actual_weights={ticker: 1.0},
        trend_rule=rule,
        target_sleeves=[{"ticker": ticker, "target_weight_pct": 100.0, "trend_rule": rule}],
        db_path=db_path,
    )
    row = comp["allocation_drift"]["rows"][0]
    return float(row.get("prev_signal", 1.0)), float(row["latest_signal"])


RAW_HEX_JS_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\b(?![_-])")


def compute_calendar_years(start_date_iso: str, end_date_iso: str) -> float:
    """Matches `ebenezer.finance.core.calculate_backtest_metrics` `(days / 365.25)` basis."""
    days = (date.fromisoformat(end_date_iso[:10]) - date.fromisoformat(start_date_iso[:10])).days
    return max(1.0 / 365.25, float(days) / 365.25)


def compute_ground_truth_metrics_for_series(
    equity_curve: List[float],
    daily_returns: List[float],
    exposures: List[float],
    rf_mean: float = 0.0,
    trading_days_per_year: int = 252,
    dates: Optional[List[str]] = None,
) -> Dict[str, float]:
    import numpy as np

    eq = np.asarray(equity_curve, dtype=float)
    rets = np.asarray(daily_returns, dtype=float)
    exp = np.asarray(exposures, dtype=float)
    if dates and len(dates) >= 2:
        years = compute_calendar_years(dates[0], dates[-1])
    else:
        years = max(1.0 / float(trading_days_per_year), len(eq) / float(trading_days_per_year))
    cagr = calculate_cagr(float(eq[-1]), float(eq[0]), years) * 100.0
    vol = calculate_annualized_volatility(eq, trading_days_per_year)
    mdd = calculate_max_drawdown(eq) * 100.0
    sharpe = calculate_sharpe_ratio(rets[1:] if len(rets) > 1 else rets, rf_mean, trading_days_per_year)
    sortino = calculate_sortino_ratio(rets[1:] if len(rets) > 1 else rets, rf_mean, trading_days_per_year)
    tim = calculate_time_in_market(exp)
    return {
        "cagr": round(cagr, 2),
        "volatility_sigma": round(vol, 2),
        "max_drawdown": round(mdd, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "time_in_market": round(tim, 1),
    }


def scan_js_text_for_raw_hex_colors(text: str, label: str = "<js>") -> List[str]:
    """
    Scans JS source text for ad-hoc raw hex color literals (`#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA`),
    including embedded template/CSS strings (e.g. `` `1px solid #dadce0` ``), outside comments
    and route/DOM fragment hashes.
    """
    cleaned = re.sub(r"/\*[\s\S]*?\*/", "", text)
    cleaned = re.sub(r"(^|[\s;])//[^\n]*", r"\1", cleaned, flags=re.MULTILINE)
    violations: List[str] = []
    for lineno, line in enumerate(cleaned.splitlines(), 1):
        for match in RAW_HEX_JS_RE.finditer(line):
            violations.append(f"{label}:{lineno} -> {match.group(0)}")
    return violations


def scan_js_for_raw_hex_colors(js_dir: Path) -> List[str]:
    """
    Scans JS files under `js_dir` (excluding vendor/) for ad-hoc raw hex color literals.
    """
    violations: List[str] = []
    for path in sorted(js_dir.rglob("*.js")):
        if "vendor" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        violations.extend(scan_js_text_for_raw_hex_colors(text, label=str(path.relative_to(js_dir))))
    return violations


def click_add_account_button(cdp_browser: Any) -> None:
    """Clicks the Add Account trigger resiliently via attribute or accessible label."""
    sel = cdp_browser.eval_js(
        """(() => {
            const direct = document.querySelector(
                '#btn-open-add-account, [data-open-account-dialog], button[data-open-dialog="account-add-dialog"], button[aria-label*="Add account" i]'
            );
            const byText = Array.from(document.querySelectorAll('#dashboard-grid button, button'))
                .find(b => /add\\s+account/i.test((b.textContent || '').trim()) && !b.closest('dialog'));
            const btn = direct || byText;
            if (!btn) return null;
            btn.setAttribute('data-e2e-add-acct', '1');
            return '[data-e2e-add-acct="1"]';
        })()"""
    )
    assert sel is not None, "Add account trigger button not found"
    cdp_browser.click(sel)


def assert_no_forbidden_jargon(text: str, *, context: str = "") -> None:
    lower = text.lower()
    hits = [term for term in FORBIDDEN_JARGON_TERMS if term in lower]
    assert hits == [], f"[{context}] Forbidden jargon found: {hits}"


def assert_age_free_stage_titles(text: str, *, context: str = "") -> None:
    """Ensures stage badge/title headings do not contain numeric ages like 59.5, 65, 73."""
    for title in AGE_FREE_STAGE_TITLES:
        # If the title appears, check the line containing it has no age numbers like 'age 65' or '(65+)',
        # while ignoring dollar figures ($65,000), percentages (50.5%, 60%), and year durations (50 yrs).
        for line in text.splitlines():
            if title in line:
                assert not re.search(
                    r"(?<![\$\.\d])\b(?:age\s*)?(?:50|55|59\.5|60|62|63|65|70|72|73|75)\b(?!(?:\.\d+)?%|,\d{3}|\s*yrs\b)",
                    line,
                    re.I,
                ), (
                    f"[{context}] Numeric age leaked in stage title line: {line!r}"
                )


def check_foreign_keys_clean(db_path: Path) -> List[Tuple[Any, ...]]:
    with get_db_connection(db_path=db_path, write=False) as conn:
        return [tuple(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]


def get_tab_ids() -> List[str]:
    return [t["tab_id"] for t in APP_TABS]


def build_legacy_backup_without_portfolios(name: str = "demo") -> Dict[str, Any]:
    """Strips `portfolios` table and `portfolio_id` columns to simulate a pre-M2 legacy backup."""
    raw = json.loads(fixture_path(name).read_text(encoding="utf-8"))
    raw = shift_sample_dates(raw)
    tables = raw.get("tables", {})
    tables.pop("portfolios", None)
    for acct in tables.get("accounts", []):
        acct.pop("portfolio_id", None)
    primary_sleeves = [
        sl
        for sl in tables.get("portfolio_sleeves", [])
        if str(sl.get("portfolio_id") or "primary").strip() == "primary"
    ]
    for sl in primary_sleeves:
        sl.pop("portfolio_id", None)
    tables["portfolio_sleeves"] = primary_sleeves
    return raw


# Resilient DOM JS helpers for browser tests
JS_FIND_CARD_BY_HEADING = """(headingSubstr) => {
    const want = headingSubstr.toLowerCase();
    const cards = Array.from(document.querySelectorAll('.widget-card, article, section'));
    return cards.find(c => {
        const h = c.querySelector('h2, h3');
        return h && (h.textContent || '').toLowerCase().includes(want);
    }) || null;
}"""
