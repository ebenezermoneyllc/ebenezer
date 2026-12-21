"""
Tests for Ebenezer Money's single-source visual token system (`ebenezer/viz_config.py`),
HTML/API token injection, CSS cascade alignment, and
raw-hex literal guard across modular JavaScript files.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict

import pytest
from fastapi.testclient import TestClient

from ebenezer.config import SURVIVAL_FLOOR_DOLLARS
from ebenezer.network_access import STRICT_CONTENT_SECURITY_POLICY
from ebenezer.viz_config import (
    ASSET_CLASS_TOKENS,
    CASH_FLOW_TOKENS,
    CHART_DEFAULTS,
    SEMANTIC_TOKENS,
    STRATEGY_SLOT_TOKENS,
    TAX_BUCKET_TOKENS,
    CONE_TOKENS,
    build_viz_config_payload,
    hex_to_rgba,
    render_viz_css_vars,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HEX_6_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
RGBA_RE = re.compile(r"^rgba\(\d{1,3},\s*\d{1,3},\s*\d{1,3},\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\)$")
RAW_HEX_JS_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\b(?![_-])")


def test_viz_token_completeness_and_hex_validity() -> None:
    for mapping in (
        SEMANTIC_TOKENS,
        TAX_BUCKET_TOKENS,
        ASSET_CLASS_TOKENS,
        CASH_FLOW_TOKENS,
        STRATEGY_SLOT_TOKENS,
        CONE_TOKENS,
        CHART_DEFAULTS,
    ):
        assert isinstance(mapping, dict) and len(mapping) > 0

    for key, value in SEMANTIC_TOKENS.items():
        if key.startswith(("shadow_", "backdrop_", "spinner_")):
            assert RGBA_RE.match(value), f"Invalid rgba token in SEMANTIC_TOKENS[{key!r}]: {value!r}"
        else:
            assert HEX_6_RE.match(value), f"Invalid hex in SEMANTIC_TOKENS[{key!r}]: {value!r}"

    for name, mapping in (
        ("TAX_BUCKET_TOKENS", TAX_BUCKET_TOKENS),
        ("ASSET_CLASS_TOKENS", ASSET_CLASS_TOKENS),
        ("CASH_FLOW_TOKENS", CASH_FLOW_TOKENS),
        ("STRATEGY_SLOT_TOKENS", STRATEGY_SLOT_TOKENS),
    ):
        for key, value in mapping.items():
            assert HEX_6_RE.match(value), f"Invalid hex in {name}[{key!r}]: {value!r}"
    assert "external_retirement_contributions" in CASH_FLOW_TOKENS

    assert len(STRATEGY_SLOT_TOKENS) == 5
    assert len({v.lower() for v in STRATEGY_SLOT_TOKENS.values()}) == 5

    for key, value in CONE_TOKENS.items():
        if key in ("paper_bgcolor", "plot_bgcolor"):
            assert value == "rgba(0, 0, 0, 0)"
        elif isinstance(value, str):
            assert HEX_6_RE.match(value), f"Invalid hex in CONE_TOKENS[{key!r}]: {value!r}"

    assert CONE_TOKENS["survival_floor_dollars"] == SURVIVAL_FLOOR_DOLLARS


def test_viz_palettes_are_non_overlapping() -> None:
    for name, mapping in (
        ("TAX_BUCKET_TOKENS", TAX_BUCKET_TOKENS),
        ("ASSET_CLASS_TOKENS", ASSET_CLASS_TOKENS),
        ("STRATEGY_SLOT_TOKENS", STRATEGY_SLOT_TOKENS),
        ("CASH_FLOW_TOKENS", CASH_FLOW_TOKENS),
    ):
        hexes = [v.lower() for v in mapping.values()]
        assert len(hexes) == len(set(hexes)), f"Duplicate hex within {name}: {mapping}"

    bucket_set = {v.lower() for v in TAX_BUCKET_TOKENS.values()}
    asset_set = {v.lower() for v in ASSET_CLASS_TOKENS.values()}
    slot_set = {v.lower() for v in STRATEGY_SLOT_TOKENS.values()}

    assert bucket_set.isdisjoint(asset_set), f"Overlap between tax buckets and asset classes: {bucket_set & asset_set}"
    assert bucket_set.isdisjoint(slot_set), f"Overlap between tax buckets and strategy slots: {bucket_set & slot_set}"
    assert asset_set.isdisjoint(slot_set), f"Overlap between asset classes and strategy slots: {asset_set & slot_set}"


def test_viz_config_zero_upstream_branding_or_banned_terms() -> None:
    payload_text = json.dumps(build_viz_config_payload())
    css_text = render_viz_css_vars()

    for label, text in (("payload", payload_text), ("css", css_text)):
        assert not re.search(r"algorithmic\s*fire", text, re.IGNORECASE), f"Upstream branding in {label}"
        assert not re.search(r"\bv2\b", text, re.IGNORECASE), f"Forbidden v2 reference in {label}"


def test_hex_to_rgba_conversion_and_validation() -> None:
    assert hex_to_rgba("#1a73e8", 0.0) == "rgba(26, 115, 232, 0)"
    assert hex_to_rgba("#1a73e8", -0.0) == "rgba(26, 115, 232, 0)"
    assert hex_to_rgba("#1A73E8", 0.42) == "rgba(26, 115, 232, 0.42)"
    assert hex_to_rgba("#fff", 1.0) == "rgba(255, 255, 255, 1)"
    assert hex_to_rgba(" #0fA ", 0.5) == "rgba(0, 255, 170, 0.5)"

    for bad_hex in ("1a73e8", "#12", "#zzzzzz", "", 123):
        with pytest.raises(ValueError):
            hex_to_rgba(bad_hex, 0.5)  # type: ignore[arg-type]

    for bad_alpha in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            hex_to_rgba("#1a73e8", bad_alpha)  # type: ignore[arg-type]


def test_render_viz_css_vars_emits_wc_tokens_and_legacy_aliases() -> None:
    css_vars = render_viz_css_vars()
    assert css_vars.startswith(":root {")
    assert css_vars.rstrip().endswith("}")

    parsed: Dict[str, str] = {}
    for line in css_vars.splitlines()[1:-1]:
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            continue
        prop, val = stripped.split(":", 1)
        parsed[prop.strip()] = val.strip().rstrip(";")

    for key in SEMANTIC_TOKENS:
        assert f"--eb-{key.replace('_', '-')}" in parsed
    for key in TAX_BUCKET_TOKENS:
        assert f"--eb-bucket-{key.replace('_', '-')}" in parsed
    for key in ASSET_CLASS_TOKENS:
        assert f"--eb-asset-{key.replace('_', '-')}" in parsed
    for key in CASH_FLOW_TOKENS:
        assert f"--eb-flow-{key.replace('_', '-')}" in parsed
    for key in STRATEGY_SLOT_TOKENS:
        assert f"--eb-strategy-{key.replace('_', '-')}" in parsed
    for key, val in CONE_TOKENS.items():
        if isinstance(val, str):
            assert f"--eb-cone-{key.replace('_', '-')}" in parsed
    for computed in ("--eb-cone-band-outer", "--eb-cone-band-inner", "--eb-cone-drawdown-fill-rgba"):
        assert computed in parsed and parsed[computed].startswith("rgba(")

    expected_aliases = (
        "--bg-page",
        "--surface",
        "--surface-muted",
        "--surface-hover",
        "--text-main",
        "--text-muted",
        "--border-color",
        "--accent",
        "--accent-hover",
        "--accent-soft",
        "--brand-green",
        "--brand-red",
        "--brand-amber",
        "--radius-card",
        "--radius-control",
        "--font-sans",
        "--font-mono",
        "--color-muted-text",
        "--color-text",
        "--color-hover-bg",
    )
    for alias in expected_aliases:
        assert alias in parsed, f"Missing CSS alias {alias}"


def test_viz_config_api_endpoints_and_html_injection(api_client: TestClient) -> None:
    expected = build_viz_config_payload()
    assert set(expected.keys()) == {
        "semantic",
        "tax_buckets",
        "asset_classes",
        "cash_flow",
        "strategy_slots",
        "wealth_cone",
        "charts",
    }

    resp = api_client.get("/api/viz-config")
    assert resp.status_code == 200
    assert resp.json() == expected

    rt_resp = api_client.get("/api/runtime-config")
    assert rt_resp.status_code == 200
    assert rt_resp.json()["viz_config"] == expected

    html_resp = api_client.get("/")
    assert html_resp.status_code == 200
    html = html_resp.text

    csp = html_resp.headers.get("content-security-policy", "")
    assert csp == STRICT_CONTENT_SECURITY_POLICY

    style_idx = html.find('<style id="eb-viz-tokens">')
    link_idx = html.find('/static/css/styles.css')
    assert style_idx != -1 and link_idx != -1 and style_idx < link_idx

    style_match = re.search(r'<style id="eb-viz-tokens">(.*?)</style>', html, re.DOTALL)
    assert style_match is not None
    style_body = style_match.group(1)
    assert "--eb-accent:" in style_body
    assert "--bg-page:" in style_body

    script_match = re.search(
        r'<script id="ebenezer-viz-config" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert script_match is not None
    parsed_json = json.loads(script_match.group(1).replace("<\\/", "</"))
    assert parsed_json == expected


def test_modular_js_has_no_ad_hoc_raw_hex_literals() -> None:
    js_root = REPO_ROOT / "ebenezer" / "static" / "js"
    offenders = []
    for js_file in sorted(js_root.rglob("*.js")):
        if "vendor" in js_file.parts:
            continue
        for lineno, line in enumerate(js_file.read_text(encoding="utf-8").splitlines(), 1):
            for match in RAW_HEX_JS_RE.findall(line):
                offenders.append(f"{js_file.relative_to(REPO_ROOT)}:{lineno}: {match}")
    assert not offenders, "Raw hex literals found in modular JS files:\n" + "\n".join(offenders)

