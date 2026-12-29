"""
Shared standards-faithful Node.js DOM + Event Delegation harness, static/dynamic
interactive control inventory, and module-scoped `live_gui_server` fixture for
Ebenezer Money's parallel GUI wiring test suites.
"""

import atexit
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple

import pytest

from ebenezer.config import CALC_MIN_MC_RUNS
from ebenezer.database import get_db_connection
import ebenezer.guides_loader as guides_loader

REPO_ROOT = Path(__file__).resolve().parent.parent

_WORKER_NODE_HARNESS_DIR: Optional[Path] = None
_WORKER_JS_MODULES_SIGNATURE: Optional[Tuple[Tuple[str, int, int], ...]] = None


def _ensure_worker_node_harness_assets() -> Tuple[Path, Path]:
    """
    Maintains a worker-scoped temp directory holding `mini_dom_harness.js` (written once)
    and an `(mtime_ns, size)`-validated `cached_js_modules.json` bundle for `/static/js/**/*.js`.
    """
    global _WORKER_NODE_HARNESS_DIR, _WORKER_JS_MODULES_SIGNATURE
    if _WORKER_NODE_HARNESS_DIR is None or not _WORKER_NODE_HARNESS_DIR.is_dir():
        created_dir = Path(tempfile.mkdtemp(prefix="_wc_node_gui_harness_"))
        atexit.register(shutil.rmtree, created_dir, True)
        _WORKER_NODE_HARNESS_DIR = created_dir
        _WORKER_JS_MODULES_SIGNATURE = None

    harness_path = _WORKER_NODE_HARNESS_DIR / "mini_dom_harness.js"
    if not harness_path.is_file():
        harness_path.write_text(NODE_GUI_HARNESS_JS, encoding="utf-8")

    cached_js_path = _WORKER_NODE_HARNESS_DIR / "cached_js_modules.json"
    static_js_root = REPO_ROOT / "ebenezer" / "static" / "js"
    js_entries: List[Tuple[Path, str, int, int]] = []
    if static_js_root.is_dir():
        for js_file in sorted(static_js_root.rglob("*.js")):
            if not js_file.is_file() or "vendor" in js_file.parts:
                continue
            st = js_file.stat()
            rel_posix = js_file.relative_to(REPO_ROOT).as_posix()
            js_entries.append((js_file, rel_posix, int(st.st_mtime_ns), int(st.st_size)))

    curr_sig = tuple((rel_p, mtime_ns, size_b) for _, rel_p, mtime_ns, size_b in js_entries)
    if _WORKER_JS_MODULES_SIGNATURE != curr_sig or not cached_js_path.is_file():
        modules_payload = {
            rel_p: js_file.read_text(encoding="utf-8")
            for js_file, rel_p, _, _ in js_entries
        }
        cached_js_path.write_text(json.dumps(modules_payload), encoding="utf-8")
        _WORKER_JS_MODULES_SIGNATURE = curr_sig

    return harness_path, cached_js_path

FORBIDDEN_UI_JARGON_RE = re.compile(
    r"\b(telemetry|lumpy|statutory|decumulation|waterfall|capex)\b",
    re.IGNORECASE,
)



class _InteractiveControlHTMLParser(HTMLParser):
    """Parses HTML to inventory interactive controls, form buttons, and accessibility labels."""

    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img",
        "input", "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: List[Tuple[str, Dict[str, str]]] = []
        self.controls: List[Dict[str, Any]] = []
        self.label_for_ids: Set[str] = set()
        self.visible_text_chunks: List[str] = []
        self.accessible_strings: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}

        if tag_l == "label" and attr_map.get("for"):
            self.label_for_ids.add(attr_map["for"])

        for a_name in ("aria-label", "placeholder", "title"):
            if attr_map.get(a_name, "").strip():
                self.accessible_strings.append(attr_map[a_name].strip())

        ancestors = list(self.stack)
        inside_label = any(t == "label" for t, _ in ancestors)
        parent_form = next((a for t, a in reversed(ancestors) if t == "form"), None)
        parent_dialog = next((a for t, a in reversed(ancestors) if t == "dialog"), None)

        is_interactive = tag_l in ("input", "select", "textarea", "button", "form") or (
            attr_map.get("role") == "tab"
        )
        if is_interactive:
            self.controls.append(
                {
                    "tag": tag_l,
                    "attrs": attr_map,
                    "inside_label": inside_label,
                    "form_id": parent_form.get("id", "") if parent_form else "",
                    "form_class": parent_form.get("class", "") if parent_form else "",
                    "dialog_id": parent_dialog.get("id", "") if parent_dialog else "",
                }
            )

        if tag_l not in self.VOID_TAGS:
            self.stack.append((tag_l, attr_map))

    def handle_data(self, data: str) -> None:
        if any(t in ("script", "style") for t, _ in self.stack):
            return
        txt = data.strip()
        if txt:
            self.visible_text_chunks.append(txt)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        for idx in range(len(self.stack) - 1, -1, -1):
            if self.stack[idx][0] == tag_l:
                del self.stack[idx:]
                break


def _canonical_control_key(ctrl: Dict[str, Any], prefix: str = "app") -> str:
    tag = ctrl["tag"]
    attrs = ctrl["attrs"]
    if attrs.get("id"):
        return f"{prefix}:#{attrs['id']}"
    if tag == "form" and attrs.get("class"):
        first_cls = attrs["class"].split()[0]
        return f"{prefix}:form.{first_cls}"
    if ctrl["form_class"] and "data-action" in attrs:
        f_cls = ctrl["form_class"].split()[0]
        return f"{prefix}:form.{f_cls} {tag}[data-action={attrs['data-action']}]"
    for data_attr in (
        "data-wash-sale-popover",
        "data-corporate-action-popover",
        "popovertarget",
        "data-action",
        "data-debt-pill",
        "data-nw-history-mode",
        "data-nw-history-range",
        "data-nw-history-scale",
        "data-sankey-preset",
        "data-sankey-cat-level",
        "data-register-range",
        "data-reconcile-account",
        "data-select-portfolio-id",
        "data-edit-portfolio-id",
        "data-portfolio-account-id",
        "data-portfolio-perf-view",
        "data-actual-returns-scope",
        "data-actual-returns-range",
        "data-drift-view",
        "data-portfolio-range",
        "data-portfolio-scale",
        "data-proj-scale",
        "data-cone-tax-mode",
        "data-spending-mode",
        "data-swr-matrix-policy",
        "data-ss-sweep-metric",
        "data-ss-sweep-slot",
        "data-ss-sweep-cell",
        "data-drill-tax-action",
        "data-edit-capex",
        "data-map-key",
        "data-opening-pos-field",
        "data-remove-opening-pos",
        "data-reconcile-field",
        "data-reconcile-pair-for",
        "data-reconcile-dl-category",
        "data-reconcile-ue-action",
        "data-split-field",
        "data-remove-tx-split",
        "data-toggle-split-tx",
        "data-restore-tx",
        "data-open-guides-track",
        "data-guide-track",
        "data-open-guide",
        "data-select-report",
        "data-unhide-report",
        "data-report-display-mode",
        "data-report-sort",
        "data-report-account-id",
        "data-program-guide",
        "data-consolidate-select",
        "data-consolidate-target",
        "data-rmd-tax-mode",
        "data-sfin-map-id",
        "data-sleeve-field",
        "data-remove-sleeve-idx",
        "data-add-strategy-sleeve",
        "data-seed-strategy-holdings",
        "data-save-portfolio-strategy",
        "data-md-select",
        "data-md-type",
        "data-md-owner",
        "data-md-closed",
        "data-cat-rule-key",
        "data-cat-rule-display",
        "data-cat-rule-tier",
        "data-cat-rule-tax-group",
        "data-cat-rule-max",
        "data-settings-cat-key",
        "data-settings-cat-display",
        "data-settings-cat-tier",
        "data-settings-cat-tax-group",
        "data-settings-cat-max",
        "data-save-category",
        "data-delete-category",
        "data-payee-rule-norm",
        "data-payee-rule-cat-filter",
        "data-payee-rule-cat",
        "data-save-payee-rule",
        "data-delete-payee-rule",
        "data-drill-cashflow",
        "data-drill-payee",
        "data-cashflow-view",
        "data-cashflow-granularity",
        "data-cashflow-bars-mode",
        "data-goto-unlinked-loan",
        "data-sort-accounts",
        "data-sort-register",
        "data-select-tx-id",
        "data-inline-cat-filter",
        "data-inline-cat-option",
        "data-inline-cat-create",
        "data-inline-editor",
        "data-review-loan-payments",
        "data-open-loan-transfer-entry",
        "data-open-workplace-contrib",
        "data-goto-starting-estimates",
        "data-edit-account",
        "data-open-category-rules",
        "data-stage",
        "data-dismiss-transition-notice",
        "data-stage-jump",
        "data-reset-stage-override",
        "data-close-legal-page",
        "data-select-register-account",
        "data-reset-register-filter",
        "data-toggle-capex-retired",
        "data-delete-capex",
        "data-complete-capex",
        "data-link-due-capex",
        "data-due-capex-tx-select",
        "data-edit-tx",
        "data-open-csv-mapper",
        "data-csv-source-mode",
        "data-wizard-path",
        "data-wiz-acct-field",
        "data-wiz-pos-field",
        "data-wiz-add-holding",
        "data-wiz-remove-row",
        "data-wiz-remove-pos",
        "data-reopen-welcome-wizard",
        "data-reset-sample",
        "data-select-sample",
        "data-load-demo",
        "data-goto-profile-settings",
        "data-goto-big-purchases",
        "data-open-dialog",
        "data-close-dialog",
    ):
        if data_attr in attrs:
            if data_attr == "data-close-dialog" and ctrl.get("dialog_id"):
                return f"{prefix}:#{ctrl['dialog_id']} {tag}[data-close-dialog]"
            if data_attr in (
                "data-wash-sale-popover",
                "data-corporate-action-popover",
                "data-nw-history-mode",
                "data-nw-history-range",
                "data-nw-history-scale",
                "data-sankey-preset",
                "data-sankey-cat-level",
                "data-register-range",
                "data-reconcile-account",
                "data-select-portfolio-id",
                "data-edit-portfolio-id",
                "data-portfolio-account-id",
                "data-reset-sample",
                "data-select-sample",
                "data-portfolio-perf-view",
                "data-actual-returns-scope",
                "data-actual-returns-range",
                "data-drift-view",
                "data-portfolio-range",
                "data-portfolio-scale",
                "data-proj-scale",
                "data-cone-tax-mode",
                "data-spending-mode",
                "data-swr-matrix-policy",
                "data-ss-sweep-metric",
                "data-ss-sweep-slot",
                "data-ss-sweep-cell",
                "data-drill-tax-action",
                "data-edit-capex",
                "data-stage-jump",
                "data-dismiss-transition-notice",
                "data-select-register-account",
                "data-toggle-capex-retired",
                "data-delete-capex",
                "data-complete-capex",
                "data-link-due-capex",
                "data-due-capex-tx-select",
                "data-edit-tx",
                "data-remove-sleeve-idx",
                "data-md-select",
                "data-md-type",
                "data-md-owner",
                "data-md-closed",
                "data-cat-rule-key",
                "data-cat-rule-display",
                "data-cat-rule-tier",
                "data-cat-rule-tax-group",
                "data-cat-rule-max",
                "data-settings-cat-key",
                "data-settings-cat-display",
                "data-settings-cat-tier",
                "data-settings-cat-tax-group",
                "data-settings-cat-max",
                "data-save-category",
                "data-delete-category",
                "data-payee-rule-norm",
                "data-payee-rule-cat-filter",
                "data-payee-rule-cat",
                "data-save-payee-rule",
                "data-delete-payee-rule",
                "data-drill-cashflow",
                "data-drill-payee",
                "data-cashflow-view",
                "data-cashflow-granularity",
                "data-cashflow-bars-mode",
                "data-goto-unlinked-loan",
                "data-sort-accounts",
                "data-sort-register",
                "data-select-tx-id",
                "data-inline-cat-filter",
                "data-inline-cat-option",
                "data-inline-cat-create",
                "data-inline-editor",
                "data-review-loan-payments",
                "data-open-loan-transfer-entry",
                "data-open-workplace-contrib",
                "data-edit-account",
                "data-remove-tx-split",
                "data-remove-opening-pos",
                "data-toggle-split-tx",
                "data-reconcile-pair-for",
                "data-reconcile-dl-category",
                "data-reconcile-ue-action",
                "data-restore-tx",
                "data-open-guides-track",
                "data-guide-track",
                "data-open-guide",
                "data-select-report",
                "data-unhide-report",
                "data-report-display-mode",
                "data-report-sort",
                "data-report-account-id",
                "data-program-guide",
                "data-consolidate-select",
                "data-consolidate-target",
                "data-rmd-tax-mode",
                "data-sfin-map-id",
                "data-csv-source-mode",
                "data-wizard-path",
                "data-wiz-add-holding",
                "data-wiz-remove-row",
                "data-wiz-remove-pos",
            ):
                return f"{prefix}:{tag}[{data_attr}]"
            return f"{prefix}:{tag}[{data_attr}={attrs[data_attr]}]"
    if ctrl["form_class"]:
        f_cls = ctrl["form_class"].split()[0]
        if attrs.get("name"):
            return f"{prefix}:form.{f_cls} {tag}[name={attrs['name']}]"
        if tag == "button":
            btn_type = attrs.get("type", "submit")
            return f"{prefix}:form.{f_cls} button[type={btn_type}]"
    if attrs.get("class"):
        first_cls = attrs["class"].split()[0]
        if first_cls.startswith("cfg-"):
            return f"{prefix}:{tag}.{first_cls}"
    return f"{prefix}:{tag}:{json.dumps(attrs, sort_keys=True)}"


# Exhaustive registry of every interactive control across `index.html` and modular `ebenezer/static/js/*.js`.
# Every control listed here MUST be actively exercised in the tests below.
REGISTERED_APP_CONTROLS: Set[str] = {
    # Navigation Tabs & App Bar
    "app:#app-tab-overview",
    "app:#app-tab-accounts",
    "app:#app-tab-portfolios",
    "app:#app-tab-projections",
    "app:#app-tab-reports",
    "app:#app-tab-guides",
    "app:#app-tab-settings",
    "app:#app-bar-datafile-select",
    "app:#btn-mobile-menu",
    "app:#btn-close-mobile-menu",
    "app:#btn-app-freshness",
    "app:#btn-refresh-now",
    "app:#btn-global-busy-cancel",
    # Inline Two-Person Profile & Tax Details Card (`#profile-form` on `Settings`)
    "app:#profile-form",
    "app:#prof-p1-name",
    "app:#prof-birth-year",
    "app:#prof-ret-age",
    "app:#prof-is-retired",
    "app:#prof-end-age",
    "app:#prof-ss-fra",
    "app:#prof-ss-age",
    "app:#prof-pension",
    "app:#prof-pension-start",
    "app:#prof-pension-cola",
    "app:#prof-pension-end",
    "app:#prof-has-partner",
    "app:#prof-p2-name",
    "app:#prof-spouse-birth-year",
    "app:#prof-spouse-ret-age",
    "app:#prof-spouse-end-age",
    "app:#prof-spouse-is-retired",
    "app:#prof-joint-pay-share",
    "app:#prof-spouse-ss-fra",
    "app:#prof-spouse-ss-age",
    "app:#prof-spouse-pension",
    "app:#prof-spouse-pension-start",
    "app:#prof-spouse-pension-cola",
    "app:#prof-spouse-pension-end",
    "app:#prof-filing-status",
    "app:#prof-household-size",
    "app:#prof-state",
    "app:#prof-user-timezone",
    "app:#prof-state-tax",
    "app:#prof-local-tax",
    "app:#prof-future-state",
    "app:#prof-future-state-year",
    "app:#btn-schedule-a-info",
    "app:#prof-itemized-deduction-mode",
    "app:#prof-override-property-tax",
    "app:#prof-override-mortgage-interest",
    "app:#prof-override-charitable",
    "app:#prof-override-medical",
    "app:#btn-retirement-planning-mode-info",
    "app:#prof-retirement-planning-mode",
    "app:#prof-retirement-spend-mode",
    "app:#prof-planned-retirement-spend",
    "app:#prof-bootstrap-threshold",
    "app:#prof-starting-net-pay",
    "app:#prof-starting-trad-contrib",
    "app:#prof-starting-roth-contrib",
    "app:#prof-starting-spending",
    "app:#prof-starting-property-tax",
    "app:#prof-starting-mortgage-interest",
    "app:#prof-starting-charitable",
    "app:#prof-starting-medical",
    "app:#prof-swr",
    "app:#prof-aca-premium",
    "app:#prof-magi-2yr",
    "app:#prof-magi-1yr",
    "app:#prof-legacy-tax",
    "app:#prof-asset-location-mode",
    "app:#btn-tax-healthcare-info",
    "app:#btn-starting-estimates-info",
    "app:#btn-optimization-goal-info",
    "app:#prof-optimization-goal",
    "app:#prof-inflation-rate",
    "app:#btn-dollars-mode-info",
    "app:#prof-dollars-mode",
    "app:#prof-spending-policy",
    "app:#prof-swr-adjustment",
    "app:#prof-change-cap-upper",
    "app:#prof-change-cap-lower",
    "app:#prof-withdrawal-floor",
    "app:#prof-tracked-market-tickers",
    "app:#prof-intraday-poll-interval",
    "app:#btn-stage-override-info",
    "app:#prof-stage-override",
    "app:#prof-enable-sepp",
    "app:#btn-bond-cash-info",
    "app:#prof-mc-runs",
    "app:#btn-tax-estate-info",
    "app:#prof-do-conversions",
    "app:#prof-extend-senior-bonus",
    "app:#prof-extend-salt-cap",
    "app:#btn-trend-params-info",
    "app:#btn-reset-trend-defaults",
    "app:#prof-slippage-rate",
    "app:#trend-override-category-select",
    "app:#prof-defensive-sweep-select",
    "app:#prof-defensive-sweep-custom",
    "app:#trend-ma-short",
    "app:#trend-ma-long",
    "app:#trend-ma-stop",
    "app:#trend-sma-short",
    "app:#trend-sma-long",
    "app:#trend-sma-stop",
    "app:#trend-mma-rf-long",
    "app:#trend-mma-b1-short",
    "app:#trend-mma-b1-stop",
    "app:#trend-mma-b1-weight",
    "app:#trend-mma-b2-short",
    "app:#trend-mma-b2-stop",
    "app:#trend-mma-b2-weight",
    "app:#trend-mma-b3-short",
    "app:#trend-mma-b3-stop",
    "app:#trend-mma-b3-weight",
    # Other Settings Tab Controls
    "app:#prof-enable-simplefin",
    "app:#market-poll-select",
    "app:#projection-poll-select",
    "app:#daily-update-time-input",
    "app:#btn-download-and-update-all",
    "app:#btn-network-access-info",
    "app:#btn-server-restart",
    "app:#btn-server-stop",
    "app:#diagnostic-log-path-display",
    "app:#btn-copy-log-path",
    "app:#btn-view-diagnostic-log",
    "app:#btn-download-diagnostic-log",
    "app:#network-bind-mode-select",
    "app:#network-passcode-display",
    "app:#btn-network-passcode-reveal",
    "app:#btn-network-passcode-save",
    "app:#btn-network-passcode-copy",
    "app:#btn-network-passcode-regenerate",
    "app:#network-tailscale-url-display",
    "app:#btn-copy-tailscale-url",
    "app:#network-lan-url-display",
    "app:#btn-copy-lan-url",
    "app:#settings-datafile-select",
    "app:#datafile-db-import-input",
    "app:#btn-datafile-new",
    "app:#btn-datafile-duplicate",
    "app:#btn-datafile-rename",
    "app:#btn-datafile-delete",
    "app:#btn-settings-program-import",
    "app:#btn-settings-simplefin",
    "app:#btn-data-portability-info",
    "app:#btn-copy-exit-converter-prompt",
    "app:#btn-export-backup-json",
    "app:#btn-settings-export-transactions-csv",
    "app:#btn-settings-export-holdings-csv",
    "app:#backup-json-import-input",
    "app:#btn-load-demo-data",
    "app:#btn-reopen-welcome-wizard",
    "app:#mcp-connect-client-select",
    "app:#mcp-connect-launch-select",
    "app:#mcp-connect-redact-checkbox",
    "app:#btn-mcp-connect-copy",
    "app:#btn-settings-consolidate-categories",
    # Dedicated Categories, Tax Schedules & Budget Caps Settings Card
    "app:#settings-category-add-form",
    "app:#new-category-name-input",
    "app:#new-category-tier-select",
    "app:#new-category-tax-group-select",
    "app:#new-category-cap-input",
    "app:#btn-add-category-rule",
    "app:input[data-settings-cat-key]",
    "app:input[data-settings-cat-display]",
    "app:select[data-settings-cat-tier]",
    "app:select[data-settings-cat-tax-group]",
    "app:input[data-settings-cat-max]",
    "app:button[data-save-category]",
    "app:button[data-delete-category]",
    # Category Delete & Reassignment Modal (`#category-delete-dialog`)
    "app:#category-delete-form",
    "app:#category-delete-reassign-filter",
    "app:#category-delete-reassign-select",
    "app:#btn-cancel-delete-category",
    "app:#btn-confirm-delete-category",
    # Safe Destructive Confirmation Modal (`#confirm-delete-dialog`)
    "app:#confirm-delete-form",
    "app:#btn-cancel-confirm-delete",
    "app:#btn-confirm-delete-entity",
    # Archive Account Selection Modal (`#archive-preview-dialog`)
    "app:#btn-close-md-preview",
    "app:#archive-preview-import-mode",
    "app:#archive-preview-new-name",
    "app:#btn-md-select-all",
    "app:#btn-md-select-active",
    "app:#btn-md-select-none",
    "app:#md-preview-search",
    "app:input[data-md-select]",
    "app:select[data-md-type]",
    "app:select[data-md-owner]",
    "app:input[data-md-closed]",
    "app:#btn-cancel-md-import",
    "app:#btn-confirm-md-import",
    # CSV Column Mapper Modal (`#csv-mapper-dialog`)
    "app:#btn-close-csv-mapper",
    "app:button[data-csv-source-mode]",
    "app:#csv-mapper-account",
    "app:#csv-mapper-file",
    "app:#csv-paste-textarea",
    "app:#btn-csv-parse-paste",
    "app:#map-date-col",
    "app:#map-payee-col",
    "app:#map-account-col",
    "app:#map-account-type-col",
    "app:#map-amount-col",
    "app:#map-debit-col",
    "app:#map-credit-col",
    "app:#map-tx-type-col",
    "app:#map-ticker-col",
    "app:#map-shares-col",
    "app:#map-price-col",
    "app:#map-fee-col",
    "app:#map-category-col",
    "app:#map-memo-col",
    "app:#map-ext-id-col",
    "app:#csv-invert-sign-checkbox",
    "app:#csv-save-mapping-checkbox",
    "app:#csv-mapper-diagnostic-textarea",
    "app:#btn-copy-csv-mapper-diagnostic",
    "app:#zero-pii-prompt-textarea",
    "app:#btn-copy-ai-prompt",
    "app:#btn-cancel-csv-mapper",
    "app:#btn-confirm-csv-import",
    # Add / Edit Account Modal (`#account-add-dialog`)
    "app:#account-add-dialog button[data-close-dialog]",
    "app:form.inline-add-account-form",
    "app:#acct-edit-id",
    "app:#acct-expected-version",
    "app:#acct-add-name",
    "app:#acct-add-type",
    "app:#acct-add-owner",
    "app:#acct-add-portfolio",
    "app:#acct-add-institution",
    "app:#acct-add-apy",
    "app:#acct-add-notes",
    "app:#acct-add-is-employer-plan",
    "app:#acct-add-is-deductible-mortgage",
    "app:#acct-add-is-inherited",
    "app:#btn-inherited-rule-info",
    "app:#acct-add-inherited-rule",
    "app:#acct-add-inherited-final-year",
    "app:#acct-add-inherited-death-year",
    "app:#acct-add-inherited-initial-divisor",
    "app:#acct-add-inherited-recalc-spouse",
    "app:#acct-add-closed",
    "app:#btn-delete-account-from-dialog",
    "app:#btn-open-opening-setup-from-acct",
    "app:#btn-submit-account-dialog",
    # Category Delete & Reassignment Modal (`#category-delete-dialog`) close icon
    "app:#category-delete-dialog button[data-close-dialog]",
    # Category Rules & Spending Caps Modal (`#category-rules-dialog`)
    "app:#category-rules-dialog button[data-close-dialog]",
    "app:#btn-dialog-consolidate-categories",
    "app:#dialog-category-add-form",
    "app:#dialog-new-category-name-input",
    "app:#dialog-new-category-tier-select",
    "app:#dialog-new-category-tax-group-select",
    "app:#dialog-new-category-cap-input",
    "app:#btn-dialog-add-category-rule",
    "app:#category-rules-form",
    "app:input[data-cat-rule-key]",
    "app:input[data-cat-rule-display]",
    "app:select[data-cat-rule-tier]",
    "app:select[data-cat-rule-tax-group]",
    "app:input[data-cat-rule-max]",
    "app:#dialog-payee-rule-pattern",
    "app:#dialog-payee-rule-norm",
    "app:#dialog-payee-rule-category-filter",
    "app:#dialog-payee-rule-category",
    "app:#btn-dialog-add-payee-rule",
    "app:#btn-dialog-apply-payee-rules",
    "app:#settings-payee-rule-pattern",
    "app:#settings-payee-rule-norm",
    "app:#settings-payee-rule-category-filter",
    "app:#settings-payee-rule-category",
    "app:#btn-settings-add-payee-rule",
    "app:#btn-settings-apply-payee-rules",
    "app:input[data-payee-rule-norm]",
    "app:input[data-payee-rule-cat-filter]",
    "app:select[data-payee-rule-cat]",
    "app:button[data-save-payee-rule]",
    "app:button[data-delete-payee-rule]",
    "app:#btn-save-category-rules",
    # Unified Register Entry Modal (`#transaction-add-dialog`)
    "app:#transaction-add-dialog button[data-close-dialog]",
    "app:form.inline-add-tx-form",
    "app:#tx-edit-id",
    "app:#tx-expected-version",
    "app:#tx-edit-was-split",
    "app:#tx-add-account",
    "app:#tx-add-type",
    "app:#tx-add-date",
    "app:#tx-add-payee",
    "app:#btn-tx-dir-out",
    "app:#btn-tx-dir-in",
    "app:#tx-add-amount",
    "app:#tx-add-transfer-account",
    "app:#tx-add-ticker",
    "app:#tx-add-asset-class",
    "app:#tx-add-shares",
    "app:#tx-add-price",
    "app:#tx-add-fee",
    "app:#tx-add-basis",
    "app:#tx-is-split-toggle",
    "app:#btn-add-tx-split-row",
    "app:input[data-split-field=target_filter]",
    "app:select[data-split-field=target]",
    "app:input[data-split-field=memo]",
    "app:input[data-split-field=amount]",
    "app:button[data-remove-tx-split]",
    "app:#tx-add-category-filter",
    "app:#tx-add-category",
    "app:#tx-is-capex-toggle",
    "app:#tx-capex-name",
    "app:#tx-add-recurrence",
    "app:#tx-capex-funding-account",
    "app:#tx-capex-ongoing-delta",
    "app:#tx-capex-end-year",
    "app:#tx-capex-notes",
    "app:#tx-add-memo",
    "app:#tx-add-reconciled",
    "app:#btn-delete-tx-from-dialog",
    "app:#btn-submit-tx-dialog",
    # Opening Balances & Holdings Modal (`#opening-setup-dialog`)
    "app:button[data-open-dialog=opening-setup-dialog]",
    "app:#opening-setup-dialog button[data-close-dialog]",
    "app:#opening-setup-form",
    "app:#opening-setup-expected-version",
    "app:#btn-opening-setup-info",
    "app:#opening-setup-account",
    "app:#opening-setup-date",
    "app:#opening-setup-cash",
    "app:#btn-opening-setup-add-ticker",
    "app:input[data-opening-pos-field=ticker]",
    "app:input[data-opening-pos-field=shares]",
    "app:input[data-opening-pos-field=cost_basis_total]",
    "app:select[data-opening-pos-field=asset_class]",
    "app:button[data-remove-opening-pos]",
    "app:#btn-submit-opening-setup",
    # Reconcile Account Modal (`#reconcile-dialog`)
    "app:#reconcile-dialog button[data-close-dialog]",
    "app:#btn-reconcile-bridge-info",
    "app:form.inline-reconcile-form",
    "app:#reconcile-account",
    "app:#reconcile-date",
    "app:#reconcile-opening-balance",
    "app:#reconcile-cash",
    "app:#reconcile-insert-adjustment",
    "app:#btn-reconcile-shares-info",
    "app:#btn-reconcile-add-ticker",
    "app:#btn-submit-reconcile",
    "app:input[data-reconcile-field=ticker]",
    "app:input[data-reconcile-field=target_shares]",
    "app:input[data-reconcile-field=cost_basis_total]",
    "app:select[data-reconcile-field=asset_class]",
    "app:select[data-reconcile-pair-for]",
    "app:select[data-reconcile-dl-category]",
    "app:select[data-reconcile-ue-action]",
    # Import Statement Modal (`#import-dialog`) & SimpleFIN Modal (`#simplefin-dialog`)
    "app:#import-dialog button[data-close-dialog]",
    "app:#btn-open-program-migration-from-import",
    "app:form.inline-file-import-form",
    "app:#import-dialog-diagnostic-textarea",
    "app:#btn-copy-import-diagnostic",
    "app:#import-account",
    "app:#import-file",
    "app:#btn-import-pull-simplefin",
    "app:button[data-open-csv-mapper=paste]",
    "app:button[data-open-csv-mapper=true]",
    "app:#btn-cancel-import-dialog",
    "app:form.inline-file-import-form button[type=submit]",
    "app:#simplefin-dialog button[data-close-dialog]",
    "app:form.inline-simplefin-form",
    "app:#btn-simplefin-disconnect",
    "app:#simplefin-account",
    "app:#simplefin-token",
    "app:select[data-sfin-map-id]",
    "app:#btn-simplefin-preview",
    "app:#btn-cancel-simplefin",
    "app:form.inline-simplefin-form button[type=submit]",
    # Household Datafile Manage Modal (`#datafile-manage-dialog`)
    "app:#datafile-manage-dialog button[data-close-dialog]",
    "app:#datafile-manage-form",
    "app:#datafile-manage-mode",
    "app:#datafile-manage-slug",
    "app:#datafile-manage-name-input",
    "app:#btn-cancel-datafile-manage",
    "app:#btn-submit-datafile-manage",
    # Guided Program Migration Modal (`#program-migration-dialog`)
    "app:#program-migration-dialog button[data-close-dialog]",
    "app:#program-migration-form",
    "app:#program-migration-diagnostic-textarea",
    "app:#btn-copy-program-migration-diagnostic",
    "app:button[data-program-guide]",
    "app:#program-migration-file",
    "app:#program-migration-mode",
    "app:#program-migration-new-name",
    "app:#program-migration-preserve-rules",
    "app:#btn-cancel-program-migration",
    "app:#btn-preview-program-migration",
    # Previewed Category Consolidation Modal (`#category-consolidate-dialog`)
    "app:#category-consolidate-dialog button[data-close-dialog]",
    "app:#category-consolidate-form",
    "app:input[data-consolidate-select]",
    "app:select[data-consolidate-target]",
    "app:#consolidate-backup-checkbox",
    "app:#btn-cancel-consolidate-categories",
    "app:#btn-confirm-consolidate-categories",
    # Add / Edit Big Purchase Modal (`#capex-edit-dialog`)
    "app:#capex-edit-dialog button[data-close-dialog]",
    "app:#capex-edit-form",
    "app:#capex-edit-id",
    "app:#capex-expected-version",
    "app:#capex-edit-name",
    "app:#capex-edit-origin",
    "app:#capex-edit-funding-source",
    "app:#capex-edit-owner",
    "app:#capex-edit-funding-account",
    "app:#capex-edit-cost",
    "app:#capex-edit-target-date",
    "app:#capex-edit-created-date",
    "app:#capex-edit-recurrence",
    "app:#capex-edit-ongoing-delta",
    "app:#capex-edit-end-year",
    "app:#capex-edit-notes",
    "app:#capex-edit-paused",
    "app:#btn-delete-capex-from-dialog",
    "app:#btn-submit-capex-dialog",
    # 6-Scenario Sample Household Picker Modal (`#sample-picker-dialog`)
    "app:#btn-close-sample-picker",
    "app:#btn-cancel-sample-picker",
    "app:button[data-select-sample]",
    "app:button[data-reset-sample]",
    # 4-Step Startup Welcome Wizard Modal (`#welcome-wizard-dialog`)
    "app:#welcome-wizard-dialog button[data-close-dialog]",
    "app:#btn-skip-welcome-wizard",
    "app:button[data-wizard-path]",
    "app:#wizard-open-ebenezer-file-input",
    "app:#wizard-step2-form",
    "app:#wiz-p1-name",
    "app:#wiz-birth-year",
    "app:#wiz-is-retired",
    "app:#wiz-ret-age",
    "app:#wiz-has-partner",
    "app:#wiz-p2-name",
    "app:#wiz-spouse-birth-year",
    "app:#wiz-spouse-is-retired",
    "app:#wiz-spouse-ret-age",
    "app:#wiz-filing-status",
    "app:#wiz-household-size",
    "app:#wiz-state",
    "app:#wiz-ss-fra",
    "app:#wiz-spouse-ss-fra",
    "app:#wiz-starting-net-pay",
    "app:#wiz-starting-trad-contrib",
    "app:#wiz-starting-roth-contrib",
    "app:#wiz-starting-spend",
    "app:#btn-wizard-back-2",
    "app:#btn-wizard-next-2",
    "app:#wizard-step3-form",
    "app:input[data-wiz-acct-field=name]",
    "app:select[data-wiz-acct-field=account_type]",
    "app:input[data-wiz-acct-field=is_employer_plan]",
    "app:select[data-wiz-acct-field=owner]",
    "app:input[data-wiz-acct-field=cash_balance]",
    "app:button[data-wiz-add-holding]",
    "app:button[data-wiz-remove-row]",
    "app:input[data-wiz-pos-field=ticker]",
    "app:input[data-wiz-pos-field=shares]",
    "app:input[data-wiz-pos-field=cost_basis]",
    "app:button[data-wiz-remove-pos]",
    "app:#btn-wizard-add-account-row",
    "app:#btn-wizard-back-3",
    "app:#btn-wizard-next-3",
    "app:#btn-wizard-export-backup",
    "app:#btn-wizard-back-4",
    "app:#btn-finish-welcome-wizard",
    "app:button[data-reopen-welcome-wizard=true]",
    "app:button[data-action=trigger-initial-eod-sync]",
    # Portfolios Tab & Create/Edit Portfolio Modal (`#portfolio-manage-dialog`)
    "app:#btn-portfolio-groups-info",
    "app:#portfolio-active-select",
    "app:#btn-portfolio-new",
    "app:#btn-portfolio-rename",
    "app:#btn-portfolio-delete",
    "app:input[data-portfolio-account-id]",
    "app:button[popovertarget=trade-highlights-popover]",
    "app:#btn-tracked-portfolios-info",
    "app:#btn-wash-sale-cooling-info",
    "app:button[data-wash-sale-popover]",
    "app:button[data-corporate-action-popover]",
    "app:button[data-select-portfolio-id]",
    "app:button[data-edit-portfolio-id]",
    "app:button[data-portfolio-perf-view]",
    "app:button[data-actual-returns-scope]",
    "app:button[data-actual-returns-range]",
    "app:button[popovertarget=actual-returns-info-popover]",
    "app:button[data-portfolio-range]",
    "app:button[data-portfolio-scale]",
    "app:#btn-portfolio-comparison-info",
    "app:#btn-portfolio-reset-zoom",
    "app:button[popovertarget=portfolio-execution-popover]",
    "app:#btn-trade-history-exit-trigger-info",
    "app:button[data-drift-view]",
    "app:#btn-drift-tax-buckets-info",
    "app:#portfolio-trade-history-sleeve-filter",
    "app:#portfolio-trade-history-kind-filter",
    "app:#strategy-selector-select",
    "app:#btn-delete-saved-strategy",
    "app:#btn-seed-strategy-holdings",
    "app:input[data-sleeve-field=ticker]",
    "app:input[data-sleeve-field=target_weight_pct]",
    "app:select[data-sleeve-field=trend_rule]",
    "app:button[data-remove-sleeve-idx]",
    "app:#btn-add-strategy-sleeve",
    "app:#btn-open-save-strategy",
    "app:#btn-save-portfolio-strategy",
    "app:#save-strategy-dialog button[data-close-dialog]",
    "app:#save-strategy-form",
    "app:#save-strategy-name-input",
    "app:#btn-cancel-save-strategy",
    "app:#btn-confirm-save-strategy",
    "app:#portfolio-manage-dialog button[data-close-dialog]",
    "app:#portfolio-manage-form",
    "app:#portfolio-manage-mode",
    "app:#portfolio-manage-id",
    "app:#portfolio-manage-version",
    "app:#portfolio-manage-name-input",
    "app:#portfolio-manage-clone-select",
    "app:#btn-cancel-portfolio-manage",
    "app:#btn-submit-portfolio-manage",
    "app:#portfolio-positions-account-filter",
    "app:#btn-export-positions-csv",
    # Overview Tab Dynamic & Community Callout Controls
    "app:#btn-dismiss-community-callout",
    "app:button[popovertarget=overview-debt-popover]",
    "app:#btn-overview-upcoming-info",
    "app:#btn-overview-goto-upcoming-accounts",
    "app:button[data-nw-history-mode]",
    "app:button[data-nw-history-range]",
    "app:button[data-nw-history-scale]",
    "app:#btn-backfill-historical-prices",
    "app:#btn-overview-run-rate-info",
    "app:#btn-overview-cushion-info",
    "app:#btn-overview-big-purchases-link",
    "app:button[data-drill-cashflow]",
    "app:button[data-drill-payee]",
    "app:button[data-cashflow-view]",
    "app:button[data-cashflow-granularity]",
    "app:button[data-cashflow-bars-mode]",
    "app:button[data-goto-unlinked-loan]",
    "app:button[data-goto-starting-estimates=true]",
    "app:button[data-open-workplace-contrib]",
    "app:button[data-sankey-preset]",
    "app:button[data-sankey-cat-level]",
    "app:#sankey-start-date",
    "app:#sankey-end-date",
    "app:#sankey-topn-input",
    "app:#btn-sankey-manage-categories",
    "app:#btn-bars-manage-categories",
    # Projections Tab Dynamic Controls
    "app:#btn-unconfigured-goto-settings",
    "app:#btn-projections-tax-vintage-info",
    "app:#btn-lifecycle-stage-info",
    "app:#btn-stage2-reserve-bridge-info",
    "app:#btn-stage3-aca-sepp-info",
    "app:#btn-stage3-sepp-info",
    "app:#btn-stage4-ss-info",
    "app:#btn-stage-irmaa-roth-info",
    "app:#btn-stage5-rmd-table-info",
    "app:#btn-scorecard-valuation-info",
    "app:#btn-scorecard-spending-info",
    "app:#btn-fi-spending-info",
    "app:#btn-fi-gap-spending-info",
    "app:#btn-decum-cashflows-info",
    "app:#btn-stage-debt-free-info",
    "app:#btn-proj-retirement-basis-info",
    "app:#retirement-basis-select",
    "app:button[data-action=whatif-test-retirement-age]",
    "app:#btn-proj-optimization-goal-info",
    "app:#optimization-goal-select",
    "app:#haircut-select",
    "app:#sorr-shock-select",
    "app:#btn-proj-override-reset",
    "app:#btn-proj-override-save",
    "app:#btn-proj-dp-precision",
    "app:#btn-proj-dp-precision-info",
    "app:#btn-toggle-what-if-drawer",
    "app:#whatif-planning-mode",
    "app:#whatif-annual-spend",
    "app:#whatif-net-income",
    "app:#whatif-ret-age",
    "app:#whatif-spouse-ret-age",
    "app:#whatif-swr",
    "app:#whatif-ss-age",
    "app:#whatif-spouse-ss-age",
    "app:#whatif-plan-end-age",
    "app:#whatif-spouse-plan-end-age",
    "app:#whatif-event-amount",
    "app:#whatif-event-year",
    "app:#whatif-event-name",
    "app:#btn-what-if-reset",
    "app:#btn-run-what-if",
    "app:#btn-what-if-save-datafile",
    "app:#btn-what-if-apply",
    "app:button[data-proj-scale]",
    "app:button[data-cone-tax-mode]",
    "app:button[data-spending-mode]",
    "app:button[data-swr-matrix-policy]",
    "app:button[popovertarget=proj-return-basis-popover]",
    "app:button[popovertarget=breakeven-r0-popover]",
    "app:button[data-action=jump-to-strategy-backtest]",
    "app:#stage3-enable-sepp-toggle",
    "app:#stage3-sepp-rate-select",
    "app:#stage3-sepp-table-select",
    "app:button[data-drill-tax-action]",
    "app:button[data-rmd-tax-mode]",
    "app:#btn-export-projections-csv",
    "app:button[data-action=open-ss-claiming-sweep]",
    "app:#btn-ss-claiming-sweep-info",
    "app:#ss-sweep-anchor-p1",
    "app:#ss-sweep-anchor-p2",
    "app:#ss-sweep-corner-scouts",
    "app:button[data-ss-sweep-metric]",
    "app:button[data-ss-sweep-slot]",
    "app:button[data-ss-sweep-cell]",
    "app:#btn-run-ss-sweep",
    "app:#btn-stop-ss-sweep",
    "app:#btn-resume-ss-sweep",
    "app:#btn-clear-ss-sweep",
    "app:#btn-ss-sweep-load-whatif",
    "app:#beneficiary-schedule-account-select",
    "app:#btn-reset-stage-override",
    "app:button[data-dismiss-transition-notice]",
    "app:button[data-goto-profile-settings=true]",
    "app:#btn-open-add-capex",
    "app:button[data-edit-capex]",
    "app:button[data-toggle-capex-retired]",
    "app:button[data-delete-capex]",
    "app:button[data-complete-capex]",
    # Legal / Informational Pages Toolbar
    "app:#btn-close-legal-page",
    "app:#btn-retry-legal-page",
    # Accounts Unified Single-Register & Quick-Start Controls
    "app:button[data-open-dialog=account-add-dialog]",
    "app:#btn-accounts-add-capex",
    "app:button[data-open-dialog=import-dialog]",
    "app:button[data-open-dialog=program-migration-dialog]",
    "app:button[data-open-dialog=reconcile-dialog]",
    "app:#btn-accounts-file-ops",
    "app:button[data-load-demo=true]",
    "app:#show-closed-accounts-toggle",
    "app:button[data-sort-accounts]",
    "app:button[data-select-register-account]",
    "app:button[data-edit-account]",
    "app:button[data-reconcile-account]",
    "app:#register-account-filter",
    "app:button[data-register-range]",
    "app:#register-start-date",
    "app:#register-end-date",
    "app:#btn-clear-register-end-date",
    "app:#register-category-filter",
    "app:#register-search-input",
    "app:#register-row-limit-input",
    "app:#register-show-superseded",
    "app:#btn-reset-register-filter",
    "app:#btn-register-export-csv",
    "app:#btn-account-sinking-fund-info",
    "app:#btn-add-register-entry",
    "app:#btn-register-load-more",
    "app:#register-select-all-checkbox",
    "app:input[data-select-tx-id]",
    "app:#register-bulk-category-filter",
    "app:#register-bulk-category-select",
    "app:#btn-register-bulk-categorize",
    "app:#btn-register-bulk-delete",
    "app:#btn-register-bulk-clear",
    "app:button[data-sort-register]",
    "app:input[data-inline-cat-filter]",
    "app:button[data-inline-cat-option]",
    "app:button[data-inline-cat-create]",
    "app:input[data-inline-editor]",
    "app:select[data-inline-editor]",
    "app:#btn-prompt-add-loan-account",
    "app:#btn-dismiss-missing-loan-prompt",
    "app:button[data-review-loan-payments]",
    "app:button[data-open-loan-transfer-entry]",
    "app:select[data-due-capex-tx-select]",
    "app:button[data-link-due-capex]",
    "app:button[data-toggle-split-tx]",
    "app:button[data-restore-tx]",
    "app:button[data-edit-tx]",
    # Curated Financial Guides Tab (`#guides-panel`) & Contextual Links
    "app:button[data-open-guides-track]",
    "app:#guides-search-input",
    "app:button[data-guide-track]",
    "app:button[data-open-guide]",
    "app:#btn-back-to-guides",
    # Reports Tab (`#reports-panel`)
    "app:button[data-select-report]",
    "app:button[data-unhide-report]",
    "app:button[data-report-display-mode]",
    "app:#report-chart-type-select",
    "app:#btn-report-export-csv",
    "app:#btn-report-hide",
    "app:#report-filter-calendar_year",
    "app:#report-filter-start_date",
    "app:#report-filter-end_date",
    "app:#report-filter-rollup_mode",
    "app:#report-filter-flow_view",
    "app:#report-filter-include_capex",
    "app:#report-filter-granularity",
    "app:#report-filter-owner",
    "app:#report-filter-min_tx_count",
    "app:#report-filter-payee_search",
    "app:#btn-report-accounts-toggle",
    "app:#btn-report-accounts-taxable",
    "app:#btn-report-accounts-all",
    "app:#btn-report-accounts-apply",
    "app:input[data-report-account-id]",
    "app:#report-filter-cost_basis_method",
    "app:#btn-report-run",
    "app:#btn-report-reset-filters",
    "app:#btn-report-save-preset",
    "app:button[data-report-sort]",
}


# Self-contained standards-faithful Node.js DOM + Event Delegation harness executing
# the real `index.html` and modular `ebenezer/static/js/*.js` scripts against a live FastAPI server on `127.0.0.1:<ephemeral_port>`.
NODE_GUI_HARNESS_JS = r"""
const VOID_TAGS = new Set([
  "area", "base", "br", "col", "embed", "hr", "img",
  "input", "link", "meta", "param", "source", "track", "wbr"
]);

function decodeEntities(str) {
  return String(str || "")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

function encodeAttr(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

class MiniClassList {
  constructor(el) {
    this.el = el;
  }
  _set() {
    const raw = this.el.attributes.get("class") || "";
    return new Set(raw.split(/\s+/).filter(Boolean));
  }
  _save(s) {
    this.el.attributes.set("class", Array.from(s).join(" "));
  }
  add(...tokens) {
    const s = this._set();
    tokens.forEach((t) => { if (t) s.add(t); });
    this._save(s);
  }
  remove(...tokens) {
    const s = this._set();
    tokens.forEach((t) => s.delete(t));
    this._save(s);
  }
  toggle(tok, force) {
    const s = this._set();
    const shouldHave = force !== undefined ? Boolean(force) : !s.has(tok);
    if (shouldHave) s.add(tok);
    else s.delete(tok);
    this._save(s);
    return shouldHave;
  }
  contains(tok) {
    return this._set().has(tok);
  }
}

class MiniEvent {
  constructor(type, options = {}) {
    this.type = type;
    this.bubbles = options.bubbles !== undefined ? Boolean(options.bubbles) : true;
    this.cancelable = options.cancelable !== undefined ? Boolean(options.cancelable) : true;
    this.defaultPrevented = false;
    this.target = null;
    this.currentTarget = null;
    this.submitter = options.submitter || null;
  }
  preventDefault() {
    if (this.cancelable) this.defaultPrevented = true;
  }
  stopPropagation() {
    this._stopped = true;
  }
}

class MiniTextNode {
  constructor(text, raw = false) {
    this.nodeType = 3;
    this.raw = Boolean(raw);
    this.data = this.raw ? String(text ?? "") : decodeEntities(text);
    this.parentNode = null;
  }
  get textContent() { return this.data; }
  set textContent(v) { this.data = String(v ?? ""); }
  serialize() { return this.raw ? this.data : encodeAttr(this.data); }
}

class MiniElement {
  constructor(tagName, ownerDocument) {
    this.nodeType = 1;
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = ownerDocument;
    this.attributes = new Map();
    this.children = [];
    this.childNodes = [];
    this.parentNode = null;
    this.listeners = new Map();
    this.classList = new MiniClassList(this);
    this._value = undefined;
    this._checked = false;
    this._selected = false;
    this._popoverOpen = false;
    this.files = [];
    this.returnValue = "";
    this.selectionStart = 0;
    this._plotlyHandlers = new Map();
  }

  on(evName, fn) {
    if (!this._plotlyHandlers.has(evName)) this._plotlyHandlers.set(evName, []);
    this._plotlyHandlers.get(evName).push(fn);
  }

  removeAllListeners(evName) {
    if (evName) this._plotlyHandlers.delete(evName);
    else this._plotlyHandlers.clear();
  }

  emitPlotly(evName, payload) {
    const fns = this._plotlyHandlers.get(evName) || [];
    fns.forEach((fn) => fn(payload));
  }

  appendChild(node) {
    if (node.parentNode) {
      node.parentNode.removeChild(node);
    }
    node.parentNode = this;
    this.childNodes.push(node);
    if (node.nodeType === 1) {
      this.children.push(node);
    }
    return node;
  }

  removeChild(node) {
    this.childNodes = this.childNodes.filter((n) => n !== node);
    this.children = this.children.filter((n) => n !== node);
    node.parentNode = null;
    return node;
  }

  remove() {
    if (this.parentNode) this.parentNode.removeChild(this);
  }

  insertAdjacentHTML(position, html) {
    const pos = String(position || "beforeend").toLowerCase();
    const frag = new MiniElement("fragment", this.ownerDocument);
    parseHtmlInto(String(html ?? ""), frag, this.ownerDocument);
    const nodes = [...frag.childNodes];
    if (pos === "beforeend") {
      nodes.forEach((n) => this.appendChild(n));
    } else if (pos === "afterbegin") {
      const existing = [...this.childNodes];
      this.childNodes = [];
      this.children = [];
      nodes.concat(existing).forEach((n) => this.appendChild(n));
    }
  }

  setAttribute(name, val) {
    const k = String(name).toLowerCase();
    const v = String(val ?? "");
    this.attributes.set(k, v);
    if (k === "checked") this._checked = true;
    if (k === "selected") this._selected = true;
  }

  getAttribute(name) {
    const k = String(name).toLowerCase();
    return this.attributes.has(k) ? this.attributes.get(k) : null;
  }

  hasAttribute(name) {
    return this.attributes.has(String(name).toLowerCase());
  }

  removeAttribute(name) {
    const k = String(name).toLowerCase();
    this.attributes.delete(k);
    if (k === "checked") this._checked = false;
    if (k === "selected") this._selected = false;
  }

  toggleAttribute(name, force) {
    const k = String(name).toLowerCase();
    const shouldHave = force !== undefined ? Boolean(force) : !this.hasAttribute(k);
    if (shouldHave) {
      this.setAttribute(k, "");
      return true;
    }
    this.removeAttribute(k);
    return false;
  }

  get open() { return this.hasAttribute("open"); }
  set open(v) {
    if (v) this.setAttribute("open", "");
    else this.removeAttribute("open");
  }

  get id() { return this.getAttribute("id") || ""; }
  set id(v) { this.setAttribute("id", v); }

  get parentElement() {
    return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null;
  }

  get name() { return this.getAttribute("name") || ""; }
  set name(v) { this.setAttribute("name", v); }

  get type() {
    const explicit = this.getAttribute("type");
    if (explicit) return explicit.toLowerCase();
    if (this.tagName === "BUTTON") return "submit";
    if (this.tagName === "INPUT") return "text";
    return "";
  }
  set type(v) { this.setAttribute("type", v); }

  get hidden() { return this.hasAttribute("hidden"); }
  set hidden(v) {
    if (v) this.setAttribute("hidden", "");
    else this.removeAttribute("hidden");
  }

  get inert() { return this.hasAttribute("inert"); }
  set inert(v) {
    if (v) this.setAttribute("inert", "");
    else this.removeAttribute("inert");
  }

  get disabled() { return this.hasAttribute("disabled"); }
  set disabled(v) {
    if (v) this.setAttribute("disabled", "");
    else this.removeAttribute("disabled");
  }

  get required() { return this.hasAttribute("required"); }
  set required(v) {
    if (v) this.setAttribute("required", "");
    else this.removeAttribute("required");
  }

  get minLength() {
    const m = this.getAttribute("minlength");
    return m ? Number(m) : -1;
  }

  get checked() { return Boolean(this._checked); }
  set checked(v) {
    this._checked = Boolean(v);
    if (this._checked) this.attributes.set("checked", "");
    else this.attributes.delete("checked");
  }

  get selected() { return Boolean(this._selected); }
  set selected(v) {
    this._selected = Boolean(v);
    if (this._selected) this.attributes.set("selected", "");
    else this.attributes.delete("selected");
  }

  get value() {
    if (this.tagName === "SELECT") {
      const opts = this.querySelectorAll("option");
      const chosen = opts.find((o) => o.selected) || opts[0];
      if (!chosen) return "";
      return chosen.hasAttribute("value") ? chosen.getAttribute("value") : chosen.textContent;
    }
    if (this.tagName === "TEXTAREA") {
      return this._value !== undefined ? this._value : this.textContent;
    }
    if (this._value !== undefined) return this._value;
    return this.getAttribute("value") || "";
  }

  set value(v) {
    const str = String(v ?? "");
    if (this.tagName === "SELECT") {
      const opts = this.querySelectorAll("option");
      opts.forEach((o) => {
        const oVal = o.hasAttribute("value") ? o.getAttribute("value") : o.textContent;
        o.selected = (oVal === str);
      });
      this._value = str;
      return;
    }
    this._value = str;
    this.selectionStart = str.length;
  }

  get maxLength() {
    const m = this.getAttribute("maxlength");
    return m !== null && m !== "" ? Number(m) : -1;
  }

  get validity() {
    const raw = String(this.value ?? "");
    const trimmed = raw.trim();
    const valueMissing =
      this.required &&
      trimmed === "" &&
      !(this.type === "file" && this.files.length > 0);
    const typeMismatch =
      this.type === "email" &&
      raw.length > 0 &&
      !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(raw);
    const tooShort = this.minLength > 0 && raw.length > 0 && raw.length < this.minLength;
    const maxLen = this.maxLength;
    const tooLong = maxLen >= 0 && raw.length > maxLen;
    let badInput = false;
    let rangeUnderflow = false;
    let rangeOverflow = false;
    let stepMismatch = false;
    if (this.type === "number" && raw !== "") {
      const num = trimmed === "" ? NaN : Number(trimmed);
      if (!Number.isFinite(num)) {
        badInput = true;
      } else {
        const minAttr = this.getAttribute("min");
        const maxAttr = this.getAttribute("max");
        const minNum = minAttr !== null && minAttr !== "" ? Number(minAttr) : NaN;
        const maxNum = maxAttr !== null && maxAttr !== "" ? Number(maxAttr) : NaN;
        if (Number.isFinite(minNum) && num < minNum) {
          rangeUnderflow = true;
        }
        if (Number.isFinite(maxNum) && num > maxNum) {
          rangeOverflow = true;
        }
        const stepAttr = this.getAttribute("step");
        if (!stepAttr || stepAttr.toLowerCase() !== "any") {
          const stepNum = stepAttr && stepAttr !== "" ? Number(stepAttr) : 1;
          if (Number.isFinite(stepNum) && stepNum > 0) {
            const base = Number.isFinite(minNum) ? minNum : 0;
            const ratio = (num - base) / stepNum;
            if (Math.abs(ratio - Math.round(ratio)) > 1e-6) {
              stepMismatch = true;
            }
          }
        }
      }
    }
    const valid =
      !valueMissing &&
      !typeMismatch &&
      !tooShort &&
      !tooLong &&
      !badInput &&
      !rangeUnderflow &&
      !rangeOverflow &&
      !stepMismatch;
    return {
      valueMissing,
      typeMismatch,
      tooShort,
      tooLong,
      badInput,
      rangeUnderflow,
      rangeOverflow,
      stepMismatch,
      valid,
    };
  }

  get validationMessage() {
    const v = this.validity;
    if (v.valid) return "";
    if (v.valueMissing) return "Please fill out this field.";
    if (v.badInput) return "Please enter a number.";
    if (v.rangeUnderflow) return `Value must be greater than or equal to ${this.getAttribute("min")}.`;
    if (v.rangeOverflow) return `Value must be less than or equal to ${this.getAttribute("max")}.`;
    if (v.stepMismatch) return "Please enter a valid value.";
    if (v.tooShort) return `Please lengthen this text to ${this.minLength} characters or more.`;
    if (v.tooLong) return `Please shorten this text to ${this.maxLength} characters or less.`;
    if (v.typeMismatch) return "Please enter a valid value.";
    return "Invalid field value.";
  }

  checkValidity() {
    if (this.tagName === "FORM") {
      const controls = this.querySelectorAll("input, select, textarea");
      return controls.every((c) => c.disabled || c.checkValidity());
    }
    return Boolean(this.validity.valid);
  }

  reportValidity() {
    return this.checkValidity();
  }

  get textContent() {
    return this.childNodes.map((n) => n.textContent).join("");
  }

  set textContent(v) {
    this.childNodes = [];
    this.children = [];
    if (v !== null && v !== undefined && String(v) !== "") {
      this.appendChild(new MiniTextNode(String(v)));
    }
  }

  get innerHTML() {
    return this.childNodes.map((n) => n.serialize()).join("");
  }

  set innerHTML(html) {
    this.childNodes = [];
    this.children = [];
    parseHtmlInto(String(html ?? ""), this, this.ownerDocument);
  }

  serialize() {
    const tag = this.tagName.toLowerCase();
    let attrStr = "";
    for (const [k, v] of this.attributes.entries()) {
      attrStr += v === "" ? ` ${k}` : ` ${k}="${encodeAttr(v)}"`;
    }
    if ((tag === "input" || tag === "option") && this._value !== undefined && !this.attributes.has("value")) {
      attrStr += ` value="${encodeAttr(this._value)}"`;
    }
    if (VOID_TAGS.has(tag)) {
      return `<${tag}${attrStr}>`;
    }
    return `<${tag}${attrStr}>${this.innerHTML}</${tag}>`;
  }

  showPopover() {
    this._popoverOpen = true;
    this.setAttribute("data-popover-open", "");
  }

  hidePopover() {
    this._popoverOpen = false;
    this.removeAttribute("data-popover-open");
  }

  togglePopover(force) {
    const shouldOpen = force !== undefined ? Boolean(force) : !this._popoverOpen;
    if (shouldOpen) this.showPopover();
    else this.hidePopover();
    return shouldOpen;
  }

  showModal() {
    this.open = true;
    this.returnValue = "";
  }

  close(retVal) {
    if (retVal !== undefined) {
      this.returnValue = String(retVal);
    }
    this.open = false;
    this.dispatchEvent(new MiniEvent("close", { bubbles: false }));
  }

  focus() {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }
  select() {}
  setSelectionRange(s) { this.selectionStart = s; }
  scrollIntoView() {}

  click() {
    const ev = new MiniEvent("click", { bubbles: true, cancelable: true });
    this.dispatchEvent(ev);
    if (!ev.defaultPrevented && this.hasAttribute("popovertarget") && this.ownerDocument) {
      const targetId = this.getAttribute("popovertarget");
      const targetEl = targetId ? this.ownerDocument.getElementById(targetId) : null;
      if (targetEl && typeof targetEl.togglePopover === "function") {
        targetEl.togglePopover();
      }
    }
    if (!ev.defaultPrevented && this.tagName === "SUMMARY" && this.parentNode && this.parentNode.tagName === "DETAILS") {
      this.parentNode.open = !this.parentNode.open;
      this.parentNode.dispatchEvent(new MiniEvent("toggle", { bubbles: false }));
    }
    if (!ev.defaultPrevented && this.tagName === "BUTTON" && this.type === "submit") {
      const form = this.closest("form");
      if (form) {
        submitFormElement(form, this);
      }
    }
  }

  addEventListener(type, fn, opts) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    const capture = typeof opts === "boolean" ? opts : Boolean(opts && opts.capture);
    this.listeners.get(type).push({ fn, capture });
  }
  removeEventListener(type, fn, opts) {
    if (!this.listeners.has(type)) return;
    const capture = typeof opts === "boolean" ? opts : Boolean(opts && opts.capture);
    this.listeners.set(
      type,
      this.listeners.get(type).filter((entry) => !(entry.fn === fn && entry.capture === capture))
    );
  }

  dispatchEvent(ev) {
    if (!ev.target) ev.target = this;
    const chain = [];
    let cur = this;
    while (cur) {
      chain.push(cur);
      cur = cur.parentNode;
    }
    this.ownerDocument._trackAsync(
      (async () => {
        // Capture phase: root -> target parent
        for (let i = chain.length - 1; i >= 1; i--) {
          if (ev._stopped) break;
          const node = chain[i];
          ev.currentTarget = node;
          const handlers = node.listeners ? (node.listeners.get(ev.type) || []) : [];
          for (const entry of handlers) {
            if (!entry.capture) continue;
            const ret = entry.fn.call(node, ev);
            if (ret && typeof ret.then === "function") {
              await ret;
            }
          }
        }
        // Target phase
        if (!ev._stopped) {
          ev.currentTarget = this;
          const targetHandlers = this.listeners ? (this.listeners.get(ev.type) || []) : [];
          for (const entry of targetHandlers) {
            const ret = entry.fn.call(this, ev);
            if (ret && typeof ret.then === "function") {
              await ret;
            }
          }
        }
        // Bubble phase: target parent -> root
        if (ev.bubbles) {
          for (let i = 1; i < chain.length; i++) {
            if (ev._stopped) break;
            const node = chain[i];
            ev.currentTarget = node;
            const handlers = node.listeners ? (node.listeners.get(ev.type) || []) : [];
            for (const entry of handlers) {
              if (entry.capture) continue;
              const ret = entry.fn.call(node, ev);
              if (ret && typeof ret.then === "function") {
                await ret;
              }
            }
          }
        }
      })()
    );
    return !ev.defaultPrevented;
  }

  matches(selector) {
    return matchesSelectorList(this, selector);
  }

  closest(selector) {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (cur.matches(selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }

  querySelectorAll(selector) {
    const out = [];
    const walk = (el) => {
      for (const child of el.children) {
        if (matchesSelectorList(child, selector)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }
}

function submitFormElement(form, submitter = null) {
  const effectiveSubmitter =
    submitter ||
    form.querySelectorAll("button, input").find((el) => {
      if (el.disabled) return false;
      if (el.tagName === "BUTTON") return el.type === "submit";
      return el.tagName === "INPUT" && el.type === "submit";
    }) ||
    null;

  if ((form.getAttribute("method") || "").toLowerCase() === "dialog") {
    const dlg = form.closest("dialog");
    const retVal = effectiveSubmitter ? (effectiveSubmitter.getAttribute("value") || "") : "";
    const submitEv = new MiniEvent("submit", { bubbles: true, cancelable: true, submitter: effectiveSubmitter });
    form.dispatchEvent(submitEv);
    if (!submitEv.defaultPrevented && dlg) {
      dlg.close(retVal);
    }
    return;
  }

  const submitEv = new MiniEvent("submit", { bubbles: true, cancelable: true, submitter: effectiveSubmitter });
  form.dispatchEvent(submitEv);
}

function matchesCompound(el, compound) {
  if (!el || el.nodeType !== 1) return false;
  let rem = compound.trim();
  if (!rem) return false;

  const attrRe = /\[([a-zA-Z0-9_-]+)(?:([\^$*]?=)(?:"([^"]*)"|'([^']*)'|([^\]]+)))?\]/g;
  const reqAttrs = [];
  rem = rem.replace(attrRe, (_, k, op, v1, v2, v3) => {
    const val = v1 !== undefined ? v1 : v2 !== undefined ? v2 : v3 !== undefined ? v3 : null;
    reqAttrs.push({ key: k.toLowerCase(), op: op || "=", val });
    return "";
  });

  const idMatch = rem.match(/#([a-zA-Z0-9_-]+)/);
  if (idMatch) {
    if (el.id !== idMatch[1]) return false;
    rem = rem.replace(/#[a-zA-Z0-9_-]+/g, "");
  }

  const classes = [];
  rem = rem.replace(/\.([a-zA-Z0-9_-]+)/g, (_, cls) => {
    classes.push(cls);
    return "";
  });
  for (const c of classes) {
    if (!el.classList.contains(c)) return false;
  }

  const tag = rem.trim();
  if (tag && tag !== "*" && el.tagName !== tag.toUpperCase()) {
    return false;
  }

  for (const a of reqAttrs) {
    if (!el.hasAttribute(a.key)) return false;
    if (a.val !== null) {
      const actual = el.getAttribute(a.key) || "";
      if (a.op === "^=" && !actual.startsWith(a.val)) return false;
      else if (a.op === "$=" && !actual.endsWith(a.val)) return false;
      else if (a.op === "*=" && !actual.includes(a.val)) return false;
      else if (a.op === "=" && actual !== a.val) return false;
    }
  }
  return true;
}

function splitSelectorTopLevel(input, splitOnWhitespace) {
  const out = [];
  let buf = "";
  let inSingle = false;
  let inDouble = false;
  let bracketDepth = 0;
  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
      buf += ch;
      continue;
    }
    if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      buf += ch;
      continue;
    }
    if (!inSingle && !inDouble) {
      if (ch === "[") {
        bracketDepth++;
        buf += ch;
        continue;
      }
      if (ch === "]" && bracketDepth > 0) {
        bracketDepth--;
        buf += ch;
        continue;
      }
      if (bracketDepth === 0) {
        if (splitOnWhitespace && /\s/.test(ch)) {
          if (buf.trim()) out.push(buf.trim());
          buf = "";
          continue;
        }
        if (!splitOnWhitespace && ch === ",") {
          if (buf.trim()) out.push(buf.trim());
          buf = "";
          continue;
        }
      }
    }
    buf += ch;
  }
  if (buf.trim()) out.push(buf.trim());
  return out;
}

function matchesSingleSelector(el, sel) {
  const parts = splitSelectorTopLevel(sel.trim(), true);
  if (parts.length === 0) return false;
  if (!matchesCompound(el, parts[parts.length - 1])) return false;
  let cur = el.parentNode;
  for (let i = parts.length - 2; i >= 0; i--) {
    while (cur && cur.nodeType === 1 && !matchesCompound(cur, parts[i])) {
      cur = cur.parentNode;
    }
    if (!cur || cur.nodeType !== 1) return false;
    cur = cur.parentNode;
  }
  return true;
}

function matchesSelectorList(el, selectorList) {
  return splitSelectorTopLevel(String(selectorList), false).some((s) =>
    matchesSingleSelector(el, s)
  );
}

function parseHtmlInto(html, rootParent, ownerDocument) {
  const cleaned = html
    .replace(/<!DOCTYPE[^>]*>/gi, "")
    .replace(/<!--[\s\S]*?-->/g, "");
  const stack = [rootParent];
  const tokenRe = /<\/([a-zA-Z0-9-]+)\s*>|<([a-zA-Z0-9-]+)((?:\s+[a-zA-Z0-9_:-]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*)\s*(\/?)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(cleaned)) !== null) {
    if (m[1]) {
      const closeTag = m[1].toUpperCase();
      for (let i = stack.length - 1; i >= 1; i--) {
        if (stack[i].tagName === closeTag) {
          stack.length = i;
          break;
        }
      }
    } else if (m[2]) {
      const openTag = m[2].toLowerCase();
      const attrChunk = m[3] || "";
      const selfClose = Boolean(m[4]) || VOID_TAGS.has(openTag);
      const el = new MiniElement(openTag, ownerDocument);
      const attrParse = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
      let am;
      while ((am = attrParse.exec(attrChunk)) !== null) {
        const ak = am[1];
        const av = am[2] !== undefined ? am[2] : am[3] !== undefined ? am[3] : am[4] !== undefined ? am[4] : "";
        el.setAttribute(ak, decodeEntities(av));
      }
      stack[stack.length - 1].appendChild(el);
      if (!selfClose) {
        stack.push(el);
        if (openTag === "script" || openTag === "style" || openTag === "textarea") {
          const endRe = new RegExp(`</${openTag}\\s*>`, "ig");
          endRe.lastIndex = tokenRe.lastIndex;
          const endM = endRe.exec(cleaned);
          if (endM) {
            const rawInner = cleaned.slice(tokenRe.lastIndex, endM.index);
            if (rawInner) {
              el.appendChild(new MiniTextNode(rawInner, openTag === "script" || openTag === "style"));
            }
            stack.pop();
            tokenRe.lastIndex = endRe.lastIndex;
          }
        }
      }
    } else if (m[5]) {
      if (m[5].length > 0) {
        stack[stack.length - 1].appendChild(new MiniTextNode(m[5]));
      }
    }
  }
}

class MiniDocument {
  constructor(html) {
    this.nodeType = 9;
    this.listeners = new Map();
    this._pending = [];
    this.activeElement = null;
    this.documentElement = new MiniElement("html", this);
    this.documentElement.parentNode = this;
    parseHtmlInto(html, this.documentElement, this);
    this.body = this.querySelector("body") || this.documentElement;
  }
  _trackAsync(p) {
    this._pending.push(p);
  }
  async flush() {
    while (this._pending.length > 0) {
      const batch = this._pending.splice(0, this._pending.length);
      await Promise.all(batch);
      await new Promise((r) => setTimeout(r, 5));
    }
  }
  createElement(tag) {
    return new MiniElement(tag, this);
  }
  getElementById(id) {
    return this.documentElement.querySelector(`#${id}`);
  }
  querySelector(sel) {
    return this.documentElement.querySelector(sel);
  }
  querySelectorAll(sel) {
    return this.documentElement.querySelectorAll(sel);
  }
  addEventListener(type, fn, opts) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    const capture = typeof opts === "boolean" ? opts : Boolean(opts && opts.capture);
    this.listeners.get(type).push({ fn, capture });
  }
  removeEventListener(type, fn, opts) {
    if (!this.listeners.has(type)) return;
    const capture = typeof opts === "boolean" ? opts : Boolean(opts && opts.capture);
    this.listeners.set(
      type,
      this.listeners.get(type).filter((entry) => !(entry.fn === fn && entry.capture === capture))
    );
  }
  async fireDOMContentLoaded() {
    const fns = this.listeners.get("DOMContentLoaded") || [];
    for (const entry of fns) {
      const fn = typeof entry === "function" ? entry : entry.fn;
      const r = fn();
      if (r && typeof r.then === "function") await r;
    }
    await this.flush();
  }
}

function normalizeGridHtml(html) {
  return String(html || "")
    .replace(/\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z/g, "<TS>")
    .replace(/Rev #[\d,]+/g, "Rev #<N>");
}

module.exports = {
  MiniDocument,
  MiniEvent,
  submitFormElement,
  normalizeGridHtml,
};
"""


def _seed_hermetic_gui_guides(guides_root: Path) -> None:
    """Seeds two schema-validated empirical guides in `tmp_path` when `data/guides/` is empty."""
    specs = [
        (
            "compounding-first-decade",
            "Why the First Decade of Saving Matters",
            "saving_and_compounding",
            "Saving & Compounding",
            1,
            "projections",
            "compound_cone_chart",
        ),
        (
            "trend-rules-and-drawdowns",
            "Trend Rules & Drawdowns in Retirement",
            "diversification_bonds_and_trend_rules",
            "Portfolio Diversification, Bonds, TIPS & Trend Rules",
            1,
            "portfolios",
            "trend_drawdown_chart",
        ),
        (
            "safe-withdrawal-guardrails-primer",
            "Flexible Spending Guardrails vs. Fixed Withdrawals",
            "safe_withdrawals_and_guardrails",
            "Safe Withdrawals & Guardrails",
            1,
            "projections",
            "swr_guardrail_chart",
        ),
    ]
    for slug, title, track_id, track_title, order, rel_tab, cid in specs:
        gdir = guides_root / slug
        gdir.mkdir(parents=True, exist_ok=True)
        extra_cross_link = (
            "\nSee [Historical Comparison](/guides/trend-rules-and-drawdowns/#historical-comparison) for drawdown detail.\n"
            if slug == "compounding-first-decade"
            else ""
        )
        guide_obj = {
            "slug": slug,
            "title": title,
            "track_id": track_id,
            "track_title": track_title,
            "order": order,
            "summary": "I compare historical compounding, drawdowns, and spending rules across decades of returns.",
            "reading_minutes": 6,
            "related_tab": rel_tab,
            "body_markdown": (
                "📌 **Summary & Key Takeaways**\n"
                "- I measure long-term real growth using g ≈ μ - σ² ÷ 2 across historical return series.\n"
                "- Keeping withdrawals aligned with portfolio drawdowns protects long-horizon survival.\n\n"
                "### Historical Comparison\n\n"
                f"{{{{chart:{cid}}}}}\n\n"
                "| Strategy | Horizon | Median Ending Wealth |\n"
                "| --- | --- | --- |\n"
                "| Buy & Hold | 30 Years | $1,420,000 |\n"
                "| Multi-Moving Average (MMA) | 30 Years | $1,680,000 |\n"
                f"{extra_cross_link}"
            ),
        }
        charts_obj = {
            cid: {
                "title": f"{title} — Wealth Path",
                "subtitle": "Inflation-adjusted portfolio value ($)",
                "data": [
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "name": "Median Path",
                        "x": [0, 10, 20, 30],
                        "y": [100000, 240000, 620000, 1420000],
                    }
                ],
                "layout": {
                    "xaxis": {"title": {"text": "Years"}},
                    "yaxis": {"title": {"text": "Portfolio Value ($)"}, "type": "log"},
                },
            }
        }
        meta_only = {k: v for k, v in guide_obj.items() if k != "body_markdown"}
        (gdir / "guide.json").write_text(json.dumps(meta_only, indent=2), encoding="utf-8")
        (gdir / "guide.md").write_text(str(guide_obj["body_markdown"]), encoding="utf-8")
        (gdir / "charts.json").write_text(json.dumps(charts_obj, indent=2), encoding="utf-8")


@pytest.fixture()
def live_gui_server(
    _module_live_gui_server: str,
    tmp_db_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
):
    """Provides the module-scoped FastAPI server backed by per-test isolated `tmp_db_path`."""
    if (
        request.node.get_closest_marker("fast_non_projection_mc") is not None
        and request.node.get_closest_marker("full_mc_runs") is None
    ):
        with get_db_connection(db_path=tmp_db_path, write=True) as conn:
            conn.execute(
                "UPDATE user_profile SET mc_runs = ? WHERE id = 1",
                (int(CALC_MIN_MC_RUNS),),
            )
    if not guides_loader.list_guides():
        fallback_guides = tmp_path / "_hermetic_gui_guides"
        _seed_hermetic_gui_guides(fallback_guides)
        monkeypatch.setattr(guides_loader, "DEFAULT_GUIDES_DIR", fallback_guides)
    yield _module_live_gui_server


def _run_node_gui_scenario(tmp_path: Path, base_url: str, scenario_js: str) -> Dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required for GUI DOM execution tests."

    harness_path, cached_js_path = _ensure_worker_node_harness_assets()

    runner_path = tmp_path / "run_scenario.js"
    runner_code = f"""
const fs = require("fs");
const path = require("path");
const {{ MiniDocument, MiniEvent, submitFormElement, normalizeGridHtml }} = require({json.dumps(str(harness_path))});
const CACHED_JS_MODULES = JSON.parse(fs.readFileSync({json.dumps(str(cached_js_path))}, "utf8"));

const BASE_URL = {json.dumps(base_url)};
const REPO_ROOT = {json.dumps(str(REPO_ROOT))};

const downloads = [];
const httpErrors = [];
let fetchHook = null;

const NativeFormData = globalThis.FormData;
class PatchedFormData extends NativeFormData {{
  constructor(formEl) {{
    super();
    if (formEl && formEl.querySelectorAll) {{
      const els = formEl.querySelectorAll("input, select, textarea");
      for (const el of els) {{
        if (!el.name || el.disabled) continue;
        if ((el.type === "checkbox" || el.type === "radio") && !el.checked) continue;
        if (el.type === "file") {{
          if (el.files && el.files[0]) this.append(el.name, el.files[0]);
        }} else {{
          this.append(el.name, el.value);
        }}
      }}
    }}
  }}
}}
globalThis.FormData = PatchedFormData;

async function appFetch(urlStr, opts = {{}}) {{
  if (fetchHook) {{
    await fetchHook(urlStr, opts);
  }}
  const fullUrl = urlStr.startsWith("http") ? urlStr : BASE_URL + urlStr;
  let resp = null;
  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {{
    try {{
      resp = await globalThis.fetch(fullUrl, opts);
      lastErr = null;
      break;
    }} catch (err) {{
      if (
        (err && err.name === "AbortError") ||
        (opts && opts.signal && opts.signal.aborted)
      ) {{
        throw err;
      }}
      lastErr = err;
      await new Promise((r) => setTimeout(r, 50 * (attempt + 1)));
    }}
  }}
  if (lastErr) {{
    throw lastErr;
  }}
  if (resp.status >= 500) {{
    httpErrors.push(`${{opts.method || "GET"}} ${{urlStr}} -> ${{resp.status}}`);
  }}
  return resp;
}}

async function bootAppPage(initialHash = "") {{
  const htmlResp = await appFetch("/");
  const html = await htmlResp.text();
  const doc = new MiniDocument(html);
  const winListeners = new Map();
  const scrollCalls = [];
  doc.querySelector("html").constructor.prototype.scrollIntoView = function (opts) {{
    scrollCalls.push({{ id: this.id || "", tagName: this.tagName, opts: opts || null }});
  }};
  const plotlyCalls = [];
  const plotlyRelayoutCalls = [];
  const intervalFns = [];
  const storageMap = new Map();
  const localStorageMock = {{
    getItem(k) {{ return storageMap.has(String(k)) ? storageMap.get(String(k)) : null; }},
    setItem(k, v) {{ storageMap.set(String(k), String(v)); }},
    removeItem(k) {{ storageMap.delete(String(k)); }},
    clear() {{ storageMap.clear(); }},
  }};
  const win = {{
    document: doc,
    localStorage: localStorageMock,
    innerWidth: 1280,
    location: {{ href: "/", hash: initialHash }},
    _scrollCalls: scrollCalls,
    _plotlyCalls: plotlyCalls,
    _plotlyRelayoutCalls: plotlyRelayoutCalls,
    _intervalFns: intervalFns,
    Plotly: {{
      react(hostEl, traces, layout, config) {{
        const yType = (layout && layout.yaxis && layout.yaxis.type) || "linear";
        const firstTrace = (traces && traces[0]) || null;
        const firstType = (firstTrace && firstTrace.type) || "scatter";
        const names = (traces || []).map((t) => t.name || t.type || "");
        const boxTag =
          firstType === "box" && Array.isArray(firstTrace.median) && firstTrace.median.length > 0
            ? ` data-box-end="${{firstTrace.median[firstTrace.median.length - 1]}}"`
            : "";
        const rec = {{ hostId: hostEl ? hostEl.id : "", traces, layout, config, yType, firstType, names }};
        plotlyCalls.push(rec);
        if (hostEl) {{
          hostEl._fullLayout = {{}};
          hostEl.__plotlyCall = rec;
          hostEl.innerHTML = `<div class="js-plotly-plot" data-y-scale="${{yType}}" data-trace-type="${{firstType}}" data-trace-count="${{(traces || []).length}}" data-trace-names="${{names.join(";")}}"${{boxTag}}></div>`;
        }}
        return Promise.resolve();
      }},
      async relayout(hostEl, update) {{
        plotlyRelayoutCalls.push({{ hostId: hostEl ? hostEl.id : "", update }});
        if (hostEl) {{
          if (!hostEl.__plotlyRelayouts) hostEl.__plotlyRelayouts = [];
          hostEl.__plotlyRelayouts.push(update);
        }}
        return Promise.resolve();
      }},
      purge(hostEl) {{
        if (hostEl) {{
          delete hostEl._fullLayout;
          delete hostEl.__plotlyCall;
          hostEl.innerHTML = "";
        }}
      }},
    }},
    addEventListener(type, fn) {{
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    }},
    dispatchHashChange(nextHash) {{
      this.location.hash = nextHash;
      const fns = winListeners.get("hashchange") || [];
      fns.forEach((fn) => doc._trackAsync(fn()));
    }},
    crypto: globalThis.crypto,
    TextEncoder: globalThis.TextEncoder,
    TextDecoder: globalThis.TextDecoder,
    btoa: globalThis.btoa,
    atob: globalThis.atob,
  }};
  const nav = {{
    clipboard: {{
      copiedText: "",
      async writeText(t) {{ this.copiedText = String(t); }},
    }},
  }};
  globalThis.URL.createObjectURL = (blob) => {{
    downloads.push(blob);
    return "blob:ebenezer-test";
  }};
  globalThis.URL.revokeObjectURL = () => {{}};

  const moduleFiles = Array.from(
    html.matchAll(/<script\\b[^>]*\\bsrc="(\\/static\\/js\\/[^"]+)"[^>]*>/gi),
    (m) => "ebenezer" + m[1].split("?")[0]
  );
  if (moduleFiles.length < 15) {{
    throw new Error(`Expected >= 15 /static/js/ script tags in GET /, found ${{moduleFiles.length}}`);
  }}
  for (const modRel of moduleFiles) {{
    const modCode = Object.prototype.hasOwnProperty.call(CACHED_JS_MODULES, modRel)
      ? CACHED_JS_MODULES[modRel]
      : fs.readFileSync(path.join(REPO_ROOT, modRel), "utf8");
    new Function("window", "document", "navigator", "fetch", "Worker", "setInterval", modCode)(
      win,
      doc,
      nav,
      appFetch,
      undefined,
      (fn, ms) => {{ intervalFns.push({{ fn, ms }}); return intervalFns.length; }}
    );
  }}
  if (!win.EBENEZER_VIZ_CONFIG || !win.EBENEZER_VIZ_CONFIG.semantic) {{
    throw new Error("eb_core.js failed to hydrate window.EBENEZER_VIZ_CONFIG from #ebenezer-viz-config");
  }}
  await doc.fireDOMContentLoaded();
  return {{ doc, win, nav, downloads, httpErrors }};
}}

async function goTab(doc, tab) {{
  doc.querySelector(`[data-app-tab="${{tab}}"]`).click();
  await doc.flush();
}}

(async () => {{
  {scenario_js}
}})().catch((err) => {{
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
}});
"""
    runner_path.write_text(runner_code, encoding="utf-8")
    proc = subprocess.run(
        [node_bin, str(runner_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"GUI scenario failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)
