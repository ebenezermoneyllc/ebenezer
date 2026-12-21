"""
API Verification Suite for Curated Financial Guides (`GET /api/guides` & `GET /api/guides/{slug}`).

Verifies:
1. Empty `guides_dir` gracefully returns `{ "tracks": CANONICAL_GUIDE_TRACKS, "guides": [] }` (`HTTP 200`).
2. Seeded temporary multi-track guides in `tmp_path` sort deterministically by `(track_order, order, slug)`,
   expose `chart_count` without leaking full chart payloads into the catalog response, and serve full
   `body_markdown` + `charts` on `GET /api/guides/{slug}`.
3. Unknown, uppercase, malformed, and path-traversal slugs return `HTTP 404` with zero `ERROR` logs.
"""

import json
import logging
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import ebenezer.guides_loader as guides_loader
from ebenezer.guides_loader import CANONICAL_GUIDE_TRACKS
from ebenezer.main import app


def _seed_temp_guide(
    guides_root: Path,
    *,
    slug: str,
    title: str,
    track_id: str,
    track_title: str,
    order: int,
    related_tab: str,
    chart_id: str,
) -> None:
    gdir = guides_root / slug
    gdir.mkdir(parents=True, exist_ok=True)
    guide_payload = {
        "slug": slug,
        "title": title,
        "track_id": track_id,
        "track_title": track_title,
        "order": order,
        "summary": "I compare historical compounding outcomes across decades of market returns.",
        "reading_minutes": 6,
        "related_tab": related_tab,
        "body_markdown": (
            "📌 **Summary & Key Takeaways**\n"
            "- I measure long-term real growth using g ≈ μ - σ² ÷ 2 across empirical return series.\n"
            "- Starting 10 years earlier adds substantial terminal wealth at $1,000/mo.\n\n"
            f"{{{{chart:{chart_id}}}}}\n\n"
            "| Horizon | Monthly Savings | Median Ending Value |\n"
            "| --- | --- | --- |\n"
            "| 20 Years | $1,000 | $412,000 |\n"
            "| 30 Years | $1,000 | $980,000 |\n"
        ),
    }
    charts_payload = {
        chart_id: {
            "title": "Real Wealth Growth ($1,000/mo)",
            "subtitle": "Inflation-adjusted compounding across 30 years",
            "data": [
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": "Median Path",
                    "x": [0, 10, 20, 30],
                    "y": [12000, 165000, 412000, 980000],
                }
            ],
            "layout": {
                "xaxis": {"title": {"text": "Years Invested"}},
                "yaxis": {"title": {"text": "Portfolio Value ($)"}, "type": "log"},
            },
        }
    }
    meta_only = {k: v for k, v in guide_payload.items() if k != "body_markdown"}
    (gdir / "guide.json").write_text(json.dumps(meta_only, indent=2), encoding="utf-8")
    (gdir / "guide.md").write_text(str(guide_payload["body_markdown"]), encoding="utf-8")
    (gdir / "charts.json").write_text(json.dumps(charts_payload, indent=2), encoding="utf-8")


def test_api_guides_empty_directory_returns_canonical_tracks_and_empty_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    empty_guides_dir = tmp_path / "empty_guides"
    empty_guides_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(guides_loader, "DEFAULT_GUIDES_DIR", empty_guides_dir)

    with TestClient(app) as client:
        resp = client.get("/api/guides")
        assert resp.status_code == 200
        body = resp.json()
        assert body["tracks"] == list(CANONICAL_GUIDE_TRACKS)
        assert body["guides"] == []


def test_api_guides_catalog_sorting_detail_payload_and_404_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    guides_root = tmp_path / "seeded_guides"
    guides_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(guides_loader, "DEFAULT_GUIDES_DIR", guides_root)

    _seed_temp_guide(
        guides_root,
        slug="trend-rules-and-drawdowns",
        title="Trend Rules & Drawdowns in Retirement",
        track_id="diversification_bonds_and_trend_rules",
        track_title="Portfolio Diversification, Bonds, TIPS & Trend Rules",
        order=2,
        related_tab="portfolios",
        chart_id="trend_cone_1",
    )
    _seed_temp_guide(
        guides_root,
        slug="compounding-first-decade",
        title="Why the First Decade of Saving Matters",
        track_id="saving_and_compounding",
        track_title="Saving & Compounding",
        order=1,
        related_tab="projections",
        chart_id="compound_growth_1",
    )

    with TestClient(app) as client:
        cat_resp = client.get("/api/guides")
        assert cat_resp.status_code == 200
        cat = cat_resp.json()
        assert len(cat["tracks"]) == 4
        assert [g["slug"] for g in cat["guides"]] == [
            "compounding-first-decade",
            "trend-rules-and-drawdowns",
        ]
        assert cat["guides"][0]["chart_count"] == 1
        assert "body_markdown" not in cat["guides"][0]
        assert "charts" not in cat["guides"][0]

        detail_resp = client.get("/api/guides/compounding-first-decade")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["slug"] == "compounding-first-decade"
        assert "{{chart:compound_growth_1}}" in detail["body_markdown"]
        assert "compound_growth_1" in detail["charts"]
        assert detail["charts"]["compound_growth_1"]["layout"]["yaxis"]["type"] == "log"

        with caplog.at_level(logging.ERROR):
            for bad_slug in (
                "missing-guide-slug",
                "UPPERCASE-SLUG",
                "../pyproject.toml",
                "compounding-first-decade/../../etc/passwd",
            ):
                r404 = client.get(f"/api/guides/{bad_slug}")
                assert r404.status_code == 404, f"Expected 404 for {bad_slug!r}, got {r404.status_code}"
        assert [rec for rec in caplog.records if rec.levelno >= logging.ERROR] == []
