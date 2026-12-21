"""
Single-Source User-Input Bounds Unit & Parity Oracles (`< 2s` Tier-1 suite).

Verifies:
  1. Every scalar, `[min, max]` range, `max_len`, and `controls[token]` entry in
     `build_user_input_bounds_payload()` matches introspected `FieldInfo.metadata` on the
     authoritative Pydantic models in `ebenezer/models.py`.
  2. All 5 resolved Python <-> HTML/JS bound drifts:
     - `CategoryRuleCreateRequest` / `CategoryRulePatchRequest` / `CategoryRuleUpdateRequest`
       `annual_max_dollars`: accepts `100_000_000.0` (`PROFILE_MAX_MONETARY_ANNUAL`) and rejects
       `100_000_001.0` (`ValidationError`).
     - `CategoryRuleCreateRequest` / `CategoryRulePatchRequest` `display_name` and
       `WhatIfOneTimeEvent.name`: accept `120` chars and reject `121` chars, and Node evaluation of
       `eb_categories.js` and `proj_state_and_whatif.js` renders `maxlength="120"`.
     - `#capex-edit-dialog` `syncCapexFormSaveButtonState` (`proj_decumulation_and_capex.js`):
       enables `Save` for `end_year = 2175` (`<= 2200`) and disables `Save` for `end_year = 2201`.
     - `AccountCreateRequest` / `AccountUpdateRequest`: enforce `institution` (`<= 120`),
       `notes` (`<= 512`), `inherited_death_year` / `inherited_final_year` (`1950..2150`), and
       `inherited_initial_divisor` (`1.0..120.0`) via `Field` metadata.
     - `TransactionCreateRequest`, `ReconcilePositionTarget`, `OpeningPositionTarget`, and
       `QuickStartPositionItem` enforce `ticker` (`<= 64`, supporting workplace 401(k) CIT IDs like
       `"VANGUARD_CIT_2045"`, while `PortfolioSleeveInput.ticker` stays `<= 16`),
       `TransactionCreateRequest` enforces `payee` (`<= 200`) and `memo` (`<= 512`), while
       `TransactionUpdateRequest` still accepts a `98,000`-char `memo` on imported CSV rows
       (while bounding `payee <= 200` and `ticker <= 64`).
  3. `eb_input_bounds.js` (`window.WC.bounds`) hydrates 100% of `[data-bound]` elements on
     `ebenezer/templates/index.html` and fails fast with a clear `Error` if `bounds` is absent.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Tuple, Type

import pytest
from pydantic import BaseModel, ValidationError

from tests._ast_repo_cache import get_cached_python_ast_and_source
from ebenezer.config import (
    PROFILE_MAX_MONETARY_ANNUAL,
    TRANSACTIONS_MAX_UPLOAD_BYTES,
    build_frontend_defaults_payload,
)
from ebenezer.finance.date_utils import eastern_today
from ebenezer.models import (
    AccountCreateRequest,
    AccountUpdateRequest,
    CapExItemCreateRequest,
    CategoryRuleCreateRequest,
    CategoryRulePatchRequest,
    CategoryRuleUpdateRequest,
    DatafileCreateRequest,
    NetworkPasscodeUpdateRequest,
    OpeningPositionTarget,
    PayeeRuleUpsertRequest,
    PortfolioCreateRequest,
    PortfolioSleeveInput,
    QuickStartPositionItem,
    ReconcilePositionTarget,
    SavedStrategyCreateRequest,
    TransactionCreateRequest,
    TransactionSplitItem,
    TransactionUpdateRequest,
    UiControlAndStrategyBounds,
    UserProfileUpdateRequest,
    WhatIfOneTimeEvent,
    build_user_input_bounds_payload,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _introspect_range(
    model_cls: Type[BaseModel], field_name: str, scale: float = 1.0
) -> Tuple[float, float]:
    info = model_cls.model_fields[field_name]
    lo = None
    hi = None
    for item in info.metadata:
        for attr in ("ge", "gt"):
            val = getattr(item, attr, None)
            if val is not None:
                lo = float(val) * scale
        for attr in ("le", "lt"):
            val = getattr(item, attr, None)
            if val is not None:
                hi = float(val) * scale
    assert lo is not None and hi is not None, f"Missing bounds on {model_cls.__name__}.{field_name}"
    return lo, hi


def _introspect_max_len(model_cls: Type[BaseModel], field_name: str) -> int:
    info = model_cls.model_fields[field_name]
    for item in info.metadata:
        val = getattr(item, "max_length", None)
        if val is not None:
            return int(val)
    raise AssertionError(f"Missing max_length on {model_cls.__name__}.{field_name}")


def test_bounds_payload_matches_pydantic_field_metadata_100pct() -> None:
    """Every entry in `build_user_input_bounds_payload()` equals introspected `FieldInfo.metadata`."""
    bounds = build_user_input_bounds_payload()
    assert build_frontend_defaults_payload()["bounds"] == bounds
    _, models_tree = get_cached_python_ast_and_source(REPO_ROOT / "ebenezer" / "models.py")
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "build_user_input_bounds_payload"
        for node in models_tree.body
    )

    curr_yr = eastern_today().year
    schema_by_lo, schema_by_hi = _introspect_range(UserProfileUpdateRequest, "birth_year")
    age_off_lo, age_off_hi = _introspect_range(UiControlAndStrategyBounds, "person_age_offset")
    assert bounds["birth_year_schema"] == [int(schema_by_lo), int(schema_by_hi)]
    assert bounds["age_offset_bounds"] == [int(age_off_lo), int(age_off_hi)]
    assert bounds["birth_year"] == [
        max(int(schema_by_lo), curr_yr - int(age_off_hi)),
        curr_yr - int(age_off_lo),
    ]

    range_specs: list[Tuple[str, Type[BaseModel], str, float]] = [
        ("swr_adjustment", UserProfileUpdateRequest, "swr_adjustment", 1.0),
        ("change_cap", UserProfileUpdateRequest, "change_cap_upper", 1.0),
        ("withdrawal_floor", UserProfileUpdateRequest, "withdrawal_floor", 1.0),
        ("mc_runs", UserProfileUpdateRequest, "mc_runs", 1.0),
        ("slippage_rate_pct", UserProfileUpdateRequest, "slippage_rate_pct", 1.0),
        ("trend_window", UiControlAndStrategyBounds, "trend_window", 1.0),
        ("stop_loss", UiControlAndStrategyBounds, "stop_loss", 1.0),
        ("swr_target_pct", UserProfileUpdateRequest, "swr_target_pct", 1.0),
        ("household_size", UserProfileUpdateRequest, "household_size", 1.0),
        ("state_tax_rate", UserProfileUpdateRequest, "state_tax_rate", 1.0),
        ("local_tax_rate", UserProfileUpdateRequest, "local_tax_rate", 1.0),
        ("future_state_year", UserProfileUpdateRequest, "future_state_year", 1.0),
        ("ss_claim_age", UserProfileUpdateRequest, "ss_claim_age", 1.0),
        ("pension_start_age", UserProfileUpdateRequest, "pension_start_age", 1.0),
        ("pension_end_age", UserProfileUpdateRequest, "pension_end_age", 1.0),
        ("retirement_age", UserProfileUpdateRequest, "retirement_age", 1.0),
        ("plan_end_age", UserProfileUpdateRequest, "plan_end_age", 1.0),
        ("legacy_tax_rate_pct", UserProfileUpdateRequest, "legacy_tax_rate", 100.0),
        ("inflation_rate_pct", UserProfileUpdateRequest, "inflation_rate", 100.0),
        ("mma_band_weight", UiControlAndStrategyBounds, "mma_band_weight", 1.0),
        ("joint_paycheck_p1_share_pct", UserProfileUpdateRequest, "joint_paycheck_p1_share_pct", 1.0),
        ("capex_year", CapExItemCreateRequest, "end_year", 1.0),
        ("capex_recurrence_years", CapExItemCreateRequest, "recurrence_years", 1.0),
        ("capex_ongoing_delta", CapExItemCreateRequest, "ongoing_annual_spend_delta", 1.0),
        ("capex_cost", CapExItemCreateRequest, "cost", 1.0),
        ("apy_percent", AccountCreateRequest, "apy_yield", 100.0),
        ("inherited_year", AccountCreateRequest, "inherited_death_year", 1.0),
        ("inherited_initial_divisor", AccountCreateRequest, "inherited_initial_divisor", 1.0),
        ("model_monetary_signed", TransactionCreateRequest, "amount", 1.0),
        ("model_monetary_nonneg", TransactionCreateRequest, "price_per_share", 1.0),
        ("quickstart_shares", QuickStartPositionItem, "shares", 1.0),
        ("sleeve_weight_pct", PortfolioSleeveInput, "target_weight_pct", 1.0),
        ("category_annual_max_dollars", CategoryRuleCreateRequest, "annual_max_dollars", 1.0),
        ("whatif_event_year", WhatIfOneTimeEvent, "year", 1.0),
        ("whatif_event_amount", WhatIfOneTimeEvent, "amount", 1.0),
        ("sankey_top_n", UiControlAndStrategyBounds, "sankey_top_n", 1.0),
        ("register_row_limit", UiControlAndStrategyBounds, "register_row_limit", 1.0),
    ]
    for key, cls, fld, scale in range_specs:
        lo, hi = _introspect_range(cls, fld, scale=scale)
        assert float(bounds[key][0]) == pytest.approx(lo), f"{key} lower mismatch"
        assert float(bounds[key][1]) == pytest.approx(hi), f"{key} upper mismatch"

    max_len_specs: list[Tuple[str, Type[BaseModel], str]] = [
        ("name_max_len", UserProfileUpdateRequest, "person_1_name"),
        ("user_timezone_max_len", UserProfileUpdateRequest, "user_timezone"),
        ("account_name_max_len", AccountCreateRequest, "name"),
        ("tracked_tickers_max_len", UserProfileUpdateRequest, "tracked_market_tickers"),
        ("ticker_max_len", PortfolioSleeveInput, "ticker"),
        ("register_ticker_max_len", TransactionCreateRequest, "ticker"),
        ("portfolio_name_max_len", PortfolioCreateRequest, "name"),
        ("saved_strategy_name_max_len", SavedStrategyCreateRequest, "name"),
        ("datafile_name_max_len", DatafileCreateRequest, "display_name"),
        ("category_key_max_len", CategoryRuleCreateRequest, "category_key"),
        ("category_display_name_max_len", CategoryRuleCreateRequest, "display_name"),
        ("payee_rule_max_len", PayeeRuleUpsertRequest, "match_pattern"),
        ("institution_max_len", AccountCreateRequest, "institution"),
        ("capex_name_max_len", CapExItemCreateRequest, "name"),
        ("whatif_event_name_max_len", WhatIfOneTimeEvent, "name"),
        ("payee_max_len", TransactionCreateRequest, "payee"),
        ("notes_max_len", AccountCreateRequest, "notes"),
        ("tx_memo_max_len", TransactionCreateRequest, "memo"),
        ("network_passcode_max_len", NetworkPasscodeUpdateRequest, "passcode"),
    ]
    for key, cls, fld in max_len_specs:
        assert bounds[key] == _introspect_max_len(cls, fld), f"{key} max_len mismatch"


def test_five_resolved_python_html_js_bound_drifts() -> None:
    """Verifies all 5 resolved Pydantic `Field` bound drifts on request schemas."""
    # Drift 1: CategoryRule annual_max_dollars bounded at 100,000,000.0 (not 1e11)
    assert PROFILE_MAX_MONETARY_ANNUAL == 100_000_000.0
    assert (
        CategoryRuleCreateRequest(
            category_key="travel", annual_max_dollars=100_000_000.0
        ).annual_max_dollars
        == 100_000_000.0
    )
    assert (
        CategoryRulePatchRequest(annual_max_dollars=100_000_000.0).annual_max_dollars
        == 100_000_000.0
    )
    assert (
        CategoryRuleUpdateRequest(
            flow_group="discretionary", annual_max_dollars=100_000_000.0
        ).annual_max_dollars
        == 100_000_000.0
    )
    with pytest.raises(ValidationError):
        CategoryRuleCreateRequest(category_key="travel", annual_max_dollars=100_000_001.0)
    with pytest.raises(ValidationError):
        CategoryRulePatchRequest(annual_max_dollars=100_000_001.0)
    with pytest.raises(ValidationError):
        CategoryRuleUpdateRequest(flow_group="discretionary", annual_max_dollars=100_000_001.0)

    # Drift 2: Category display_name and WhatIfOneTimeEvent.name accept 120 chars and reject 121
    s120 = "A" * 120
    s121 = "A" * 121
    assert CategoryRuleCreateRequest(category_key="dining", display_name=s120).display_name == s120
    assert CategoryRulePatchRequest(display_name=s120).display_name == s120
    assert WhatIfOneTimeEvent(year=2030, amount=25_000.0, name=s120).name == s120
    with pytest.raises(ValidationError):
        CategoryRuleCreateRequest(category_key="dining", display_name=s121)
    with pytest.raises(ValidationError):
        CategoryRulePatchRequest(display_name=s121)
    with pytest.raises(ValidationError):
        WhatIfOneTimeEvent(year=2030, amount=25_000.0, name=s121)

    # Drift 4: AccountCreateRequest / AccountUpdateRequest Field metadata bounds
    acct_ok = AccountCreateRequest(
        name="Primary Brokerage",
        account_type="traditional",
        institution="I" * 120,
        notes="N" * 512,
        is_inherited=True,
        inherited_death_year=1950,
        inherited_final_year=2150,
        inherited_initial_divisor=120.0,
    )
    assert acct_ok.inherited_death_year == 1950
    assert acct_ok.inherited_final_year == 2150
    assert acct_ok.inherited_initial_divisor == 120.0

    for cls, base_kw in (
        (AccountCreateRequest, {"name": "Acct", "account_type": "checking"}),
        (AccountUpdateRequest, {}),
    ):
        assert _introspect_max_len(cls, "institution") == 120
        assert _introspect_max_len(cls, "notes") == 512
        assert _introspect_range(cls, "inherited_death_year") == (1950.0, 2150.0)
        assert _introspect_range(cls, "inherited_final_year") == (1950.0, 2150.0)
        assert _introspect_range(cls, "inherited_initial_divisor") == (1.0, 120.0)
        with pytest.raises(ValidationError):
            cls(**base_kw, institution="I" * 121)
        with pytest.raises(ValidationError):
            cls(**base_kw, notes="N" * 513)
        with pytest.raises(ValidationError):
            cls(**base_kw, inherited_death_year=1949)
        with pytest.raises(ValidationError):
            cls(**base_kw, inherited_final_year=2151)
        with pytest.raises(ValidationError):
            cls(**base_kw, inherited_initial_divisor=0.9)
        with pytest.raises(ValidationError):
            cls(**base_kw, inherited_initial_divisor=120.1)

    # Drift 5: TransactionCreateRequest, ReconcilePositionTarget, OpeningPositionTarget,
    # QuickStartPositionItem (`register_ticker <= 64` for workplace CITs vs `PortfolioSleeveInput.ticker <= 16`),
    # TransactionSplitItem, and 98,000-char CSV memo preservation on TransactionUpdateRequest
    assert PortfolioSleeveInput(ticker="T" * 16, target_weight_pct=50.0).ticker == "T" * 16
    with pytest.raises(ValidationError):
        PortfolioSleeveInput(ticker="T" * 17, target_weight_pct=50.0)
    assert ReconcilePositionTarget(ticker="VANGUARD_CIT_2045", target_shares=10.0).ticker == "VANGUARD_CIT_2045"
    assert ReconcilePositionTarget(ticker="T" * 64, target_shares=10.0).ticker == "T" * 64
    assert OpeningPositionTarget(ticker="T" * 64, shares=10.0).ticker == "T" * 64
    assert QuickStartPositionItem(ticker="T" * 64, shares=10.0).ticker == "T" * 64
    with pytest.raises(ValidationError):
        ReconcilePositionTarget(ticker="T" * 65, target_shares=10.0)
    with pytest.raises(ValidationError):
        OpeningPositionTarget(ticker="T" * 65, shares=10.0)
    with pytest.raises(ValidationError):
        QuickStartPositionItem(ticker="T" * 65, shares=10.0)

    tx_ok = TransactionCreateRequest(
        account_id=1,
        posted_date="2026-06-01",
        payee="P" * 200,
        ticker="T" * 64,
        memo="M" * 512,
        amount=-25.0,
    )
    assert len(tx_ok.payee) == 200
    assert len(tx_ok.ticker) == 64
    assert len(tx_ok.memo) == 512
    assert len(TransactionSplitItem(amount=-10.0, memo="S" * 512).memo) == 512

    with pytest.raises(ValidationError):
        TransactionCreateRequest(account_id=1, posted_date="2026-06-01", payee="P" * 201)
    with pytest.raises(ValidationError):
        TransactionCreateRequest(account_id=1, posted_date="2026-06-01", ticker="T" * 65)
    with pytest.raises(ValidationError):
        TransactionCreateRequest(account_id=1, posted_date="2026-06-01", memo="M" * 513)
    with pytest.raises(ValidationError):
        TransactionSplitItem(amount=-10.0, memo="S" * 513)
    with pytest.raises(ValidationError):
        TransactionUpdateRequest(payee="P" * 201)
    with pytest.raises(ValidationError):
        TransactionUpdateRequest(ticker="T" * 65)

    long_csv_memo = "X" * 98_000
    assert _introspect_max_len(TransactionUpdateRequest, "memo") == TRANSACTIONS_MAX_UPLOAD_BYTES
    upd_ok = TransactionUpdateRequest(
        payee="Edited Merchant", category="groceries", memo=long_csv_memo
    )
    assert upd_ok.memo == long_csv_memo


def test_node_eb_input_bounds_hydration_and_js_drifts(tmp_path: Path) -> None:
    """
    Fast Node check verifying:
      - `WC.bounds.applyInputBounds(document)` hydrates 100% of `[data-bound]` inputs on `index.html`.
      - `WC.bounds` throws a clear `Error` when `bounds` is absent (zero JS fallback literals).
      - `eb_categories.js` renders `maxlength="120"` on category `display_name` inputs.
      - `proj_state_and_whatif.js` renders `maxlength="120"` on `#whatif-event-name`.
      - `proj_decumulation_and_capex.js` `syncCapexFormSaveButtonState` enables `Save` at
        `end_year = 2175` (`<= 2200`) and disables `Save` at `end_year = 2201`.
    """
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required for JS bounds hydration test"


    # Render index.html via TestClient without spinning up a socket server, or run fast VM check:
    rt_defaults = build_frontend_defaults_payload()
    bounds = rt_defaults["bounds"]

    # Fast standalone Node VM script (< 0.25s) testing hydration, fail-fast, and all JS drifts
    runner = tmp_path / "verify_bounds.js"
    runner.write_text(
        r"""
        "use strict";
        const fs = require("fs");
        const path = require("path");
        const vm = require("vm");

        const repoRoot = process.argv[2];
        const defaultsPayload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
        const htmlSrc = fs.readFileSync(path.join(repoRoot, "ebenezer/templates/index.html"), "utf8");

        // Parse every <input> and <textarea> with data-bound from index.html
        const tagRe = /<(input|textarea)\b([^>]*)>/gi;
        const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
        const elements = [];
        const byId = new Map();

        function makeEl(tag, initAttrs) {
          const attrs = new Map(Object.entries(initAttrs));
          const el = {
            tagName: tag.toUpperCase(),
            hidden: attrs.has("hidden"),
            disabled: attrs.has("disabled"),
            value: attrs.get("value") || "",
            checked: attrs.has("checked"),
            textContent: "",
            innerHTML: "",
            getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
            setAttribute(k, v) {
              const sv = String(v);
              attrs.set(k, sv);
              if (k === "value") this.value = sv;
            },
            hasAttribute(k) { return attrs.has(k); },
            removeAttribute(k) { attrs.delete(k); },
            addEventListener() {},
            querySelectorAll() { return []; },
            querySelector() { return null; },
            closest() { return null; },
          };
          Object.defineProperty(el, "id", {
            get() { return attrs.get("id") || ""; },
          });
          return el;
        }

        let m;
        while ((m = tagRe.exec(htmlSrc)) !== null) {
          const init = {};
          let am;
          while ((am = attrRe.exec(m[2])) !== null) {
            init[am[1]] = am[2] !== undefined ? am[2] : "";
          }
          const el = makeEl(m[1], init);
          elements.push(el);
          if (el.id) byId.set(el.id, el);
        }
        // Add #btn-submit-capex-dialog, #capex-edit-target-date, #capex-edit-created-date-wrap, #capex-edit-end-year-wrap
        for (const extraId of [
          "btn-submit-capex-dialog",
          "capex-edit-target-date",
          "capex-edit-created-date",
          "capex-edit-created-date-wrap",
          "capex-edit-end-year-wrap",
        ]) {
          if (!byId.has(extraId)) {
            const ex = makeEl("div", { id: extraId });
            elements.push(ex);
            byId.set(extraId, ex);
          }
        }

        const rtScriptEl = {
          textContent: JSON.stringify({ mode: "local", defaults: defaultsPayload, viz_config: { semantic: { ok: "#00aa00" } } }),
        };
        const vizScriptEl = {
          textContent: JSON.stringify({ semantic: { ok: "#00aa00" } }),
        };
        byId.set("runtime-config-data", rtScriptEl);
        byId.set("ebenezer-viz-config", vizScriptEl);

        const doc = {
          getElementById(id) { return byId.get(id) || null; },
          querySelectorAll(sel) {
            if (sel === "[data-bound]") {
              return elements.filter((e) => e.getAttribute("data-bound"));
            }
            return [];
          },
          querySelector() { return null; },
          addEventListener() {},
          documentElement: { style: { setProperty() {} } },
        };

        const ctx = {
          console,
          Intl,
          Set,
          Map,
          URLSearchParams,
          Math,
          Number,
          String,
          Boolean,
          Array,
          Object,
          JSON,
          Date,
          RegExp,
          Error,
          Promise,
          setTimeout,
          clearTimeout,
          document: doc,
          location: { hash: "#overview", search: "?skip_onboarding=1" },
          fetch: async () => ({ ok: true, status: 200, json: async () => ({}) }),
        };
        ctx.window = ctx;
        ctx.globalThis = ctx;
        vm.createContext(ctx);

        for (const rel of [
          "ebenezer/static/js/eb_text_key.js",
          "ebenezer/static/js/eb_core.js",
          "ebenezer/static/js/eb_input_bounds.js",
          "ebenezer/static/js/eb_dialogs_and_sync.js",
          "ebenezer/static/js/eb_categories.js",
          "ebenezer/static/js/eb_charts_shared.js",
          "ebenezer/static/js/projections/proj_state_and_whatif.js",
          "ebenezer/static/js/projections/proj_lifecycle_stages.js",
          "ebenezer/static/js/projections/proj_decumulation_and_capex.js",
        ]) {
          const code = fs.readFileSync(path.join(repoRoot, rel), "utf8");
          vm.runInContext(code, ctx, { filename: rel });
        }

        // 1. Hydrate all [data-bound] elements on index.html
        ctx.WC.bounds.applyInputBounds(doc);
        const boundEls = doc.querySelectorAll("[data-bound]");
        const hydratedSummary = {};
        for (const el of boundEls) {
          const tok = el.getAttribute("data-bound");
          const spec = defaultsPayload.bounds.controls[tok];
          for (const k of ["min", "max", "step", "minlength", "maxlength"]) {
            if (spec[k] !== undefined) {
              if (el.getAttribute(k) !== String(spec[k])) {
                throw new Error(`Hydration mismatch on ${el.id || tok}.${k}: got ${el.getAttribute(k)} vs ${spec[k]}`);
              }
            }
          }
          if (el.id) hydratedSummary[el.id] = { min: el.getAttribute("min"), max: el.getAttribute("max"), maxlength: el.getAttribute("maxlength") };
        }

        // 2. Category display_name input renders maxlength="120"
        const catHtml = ctx.WC.ui.renderUnifiedCategoryRowsHtml(
          [{ category_key: "groceries", label: "Groceries", flow_group: "essential", tax_group: "none", spend_12m: 5000, tx_count_total: 12, version: 1 }],
          "settings"
        );

        // 3. What-If #whatif-event-name renders maxlength="120"
        ctx.WC.state.payload = {
          user_profile: { age: 68, is_retired: true, filing_status: "single", has_partner: false, plan_end_age: 95, ss_claim_age: 67 },
          widgets: { lifecycle_telemetry: { stage_detection: { is_retired_plan: true } }, cash_flow_run_rate: {} },
        };
        const whatIfHtml = ctx.WC.projections.renderWhatIfDrawerHtml(ctx.WC.state.payload);

        // 4. CapEx Save button state at end_year = 2175 vs 2201
        byId.get("capex-edit-name").value = "Roof Replacement";
        byId.get("capex-edit-cost").value = "-25000";
        byId.get("capex-edit-target-date").value = "2030-06-15";
        byId.get("capex-edit-created-date-wrap").hidden = true;
        byId.get("capex-edit-recurrence").value = "15";
        byId.get("capex-edit-end-year-wrap").hidden = false;

        byId.get("capex-edit-end-year").value = "2175";
        ctx.WC.projections.syncCapexFormSaveButtonState();
        const disabledAt2175 = Boolean(byId.get("btn-submit-capex-dialog").disabled);

        byId.get("capex-edit-end-year").value = "2201";
        ctx.WC.projections.syncCapexFormSaveButtonState();
        const disabledAt2201 = Boolean(byId.get("btn-submit-capex-dialog").disabled);

        // 5. Fail-fast when bounds is missing
        const savedBounds = ctx.WC.state.runtimeConfig.defaults.bounds;
        delete ctx.WC.state.runtimeConfig.defaults.bounds;
        let threwOnMissing = false;
        try {
          ctx.WC.bounds.raw();
        } catch (err) {
          threwOnMissing = /bounds/i.test(String(err.message || err));
        } finally {
          ctx.WC.state.runtimeConfig.defaults.bounds = savedBounds;
        }

        process.stdout.write(JSON.stringify({
          boundCount: boundEls.length,
          catHtml,
          whatIfHtml,
          disabledAt2175,
          disabledAt2201,
          threwOnMissing,
        }));
        """,
        encoding="utf-8",
    )
    defaults_json_path = tmp_path / "defaults.json"
    defaults_json_path.write_text(json.dumps(rt_defaults), encoding="utf-8")

    proc = subprocess.run(
        [node_bin, str(runner), str(REPO_ROOT), str(defaults_json_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node bounds check failed:\n{proc.stderr}\n{proc.stdout}"
    out: dict[str, Any] = json.loads(proc.stdout)

    assert out["boundCount"] >= 110
    assert out["threwOnMissing"] is True
    assert 'data-bound="category_display_name" maxlength="120"' in out["catHtml"]
    assert 'data-bound="category_key" maxlength="80"' in out["catHtml"]
    assert (
        f'max="{int(bounds["category_annual_max_dollars"][1])}"' in out["catHtml"]
    )
    whatif_compact = " ".join(out["whatIfHtml"].split())
    assert 'id="whatif-event-name" data-bound="whatif_event_name" maxlength="120"' in whatif_compact
    assert out["disabledAt2175"] is False
    assert out["disabledAt2201"] is True
