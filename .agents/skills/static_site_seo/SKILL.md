---
name: static_site_seo
description: >-
  Audits, designs, and verifies technical SEO, long-tail search architecture, Core Web Vitals,
  structured data (JSON-LD), Cloudflare Pages headers and 404 handling, AI search discoverability
  (llms.txt, robots.txt, RSS), and public marketing-page copy hygiene for Ebenezer Money's static site
  (scripts/build_static_demo.py and scripts/static_site_pages.py). Use when building, refactoring, or
  auditing static landing pages, guides, sitemaps, brand share cards, or Cloudflare Pages bundles.
---

# Static-Site SEO, Page Budgets & Public Copy Standards

I follow this checklist whenever building, refactoring, or auditing `ebenezermoney.com` (`scripts/build_static_demo.py`, `scripts/static_site_pages.py`, `ebenezer/templates/index.html`, `ebenezer/static/css/styles.css`, and `scripts/brand/layout.py`) so crawlability, Core Web Vitals, long-tail search targeting, structured data, and public copy stay verified by automated checks.

---

## 1. HTML Page Length, Payload Budgets & Hydration

1. **Stay Well Below Googlebot's `2 MB` Uncompressed HTML Cutoff**:
   - Googlebot silently truncates uncompressed HTML at `2 MB` (`2,097,152` bytes) with `200 OK` and zero Search Console warnings; any `<script>`, link, or JSON-LD past `2 MB` is ignored.
   - Keep static landing/content HTML pages **`< 40 KB`** (`/` hard test cap `< 40,960` bytes) and interactive JS app shells (`/demo/index.html`) **`< 512 KB`** raw HTML.
   - Never inline multi-megabyte JSON data snapshots inside indexable HTML. Hydrate `/demo/` asynchronously from `/demo_snapshot.json` (and on `?scenario=<slug>` deep links, fetch only `/scenarios/<slug>/demo_snapshot.json` directly rather than downloading the default snapshot first).
   - Avoid `<link rel="preload" as="fetch">` on conditional JSON assets unless every route uses the preloaded URL with matching `credentials` mode (otherwise Chrome logs console warnings that break headless E2E checks).
2. **Prevent Layout Shift (`CLS`) & Render-Blocking Scripts on Content Pages**:
   - Reserve explicit `min-block-size` (at least `360px`) in `ebenezer/static/css/styles.css` on every JS-hydrated chart host container so guide text never shifts when charts mount.
   - Load heavy client-side charting libraries (`plotly.min.js`) on static guide pages with `defer fetchpriority="low"` (and `defer` on `eb_static_guide_charts.js`) so article prose paints immediately without blocking HTML parsing.
   - Cache heavy static vendor and brand assets in `_headers` with multi-day `Cache-Control` rules (`public, max-age=2592000, stale-while-revalidate=86400` for `/static/vendor/*`; `max-age=604800` for `/static/brand/*`).

---

## 2. SERP `<title>`, `<meta name="description">` & Long-Tail Architecture

1. **Strict Character Budgets Across 100% of Pages**:
   - Enforce **`len(<title>) ≤ 65` characters** (including brand suffix) and **`len(<meta name="description">) ≤ 160` characters** across **every** emitted HTML page (home, core pages, legal pages, and all 27 guides), verified in `tests/test_static_demo_build.py`.
   - Maintain curated per-slug SERP titles and complete-sentence descriptions (`GUIDE_SEO_METADATA` in `scripts/static_site_pages.py`) rather than relying on blind truncation.
   - In programmatic fallback trimmers, never split sentences on abbreviations (`U.S.`, `vs.`), never end on dangling stopwords (`of`, `to`, `for`, `and`, `the`), and strip any unclosed opening parenthesis (`(`). Always inspect every emitted title and description after changes.
2. **Zero Title Keyword Cannibalization & Long-Tail Ownership**:
   - Assign **each core page one non-overlapping primary search cluster** in `<title>` and `<h1>` so sibling pages never compete for the same opening phrase:
     * `/` — Local-first, self-hosted personal finance (brand + primary category, unified 3-screenshot showcase, proof strip, quick answers, and download)
     * `/self-hosted/` — Self-hosted native desktop launcher, Docker, Tailscale, `git pull` upgrades, offline SQLite, SimpleFIN & OFX/QFX, and open exports
     * `/compare/` — Dated (`As of <Month Year>`) high-level architectural comparisons & migrations (Quicken, Moneydance, GnuCash, Boldin, ProjectionLab, Actual Budget, Firefly III, Beancount, hledger, Monarch, YNAB, Bogleheads RPM), keeping algorithmic contrasts vendor-neutral
     * `/retirement-tax-planner/` — OBBBA retirement tax, Roth conversions, ACA 400% FPL cliff, 2-year Medicare IRMAA, Bellman DP, SECURE 2.0 RMDs, Rule 72(t) SEPP, 10-year Inherited IRAs, and local portfolio backtesting
     * `/architecture/` — Python & SQLite architecture, 64-bit NumPy solver internals, GitHub Actions CI, code test coverage matrix, Fair Source (`FSL-1.1-ALv2` -> Apache 2.0 after 2 years) overview, `.agents/AGENTS.md` AI coding guides, and declarative built-in reports
     * `/guides/` (+ 27 guides) — 4-track catalog and plain-English quantitative financial guides
     * `/demo/` — Zero-signup 6-household live interactive demo
   - Audit keyword presence across `<title>`, `<h1>`, and body copy quantitatively whenever adding or restructuring pages.

---

## 3. Cloudflare Pages & Static Hosting Hygiene

1. **Eliminate Soft 404s**:
   - Always emit a standalone `404.html` (`<meta name="robots" content="noindex, follow">`, zero `<link rel="canonical">`, excluded from `sitemap.xml`). Without `404.html`, Cloudflare Pages enters SPA fallback mode and returns `HTTP 200` with homepage HTML on every nonexistent path.
2. **Block Preview Subdomain Duplicate Indexing**:
   - Emit domain-scoped `X-Robots-Tag: noindex, nofollow` rules in `_headers` for `https://ebenezermoney.pages.dev/*` and `https://*.ebenezermoney.pages.dev/*`.
3. **Keep Hydration Subresources Crawlable While Preventing Indexation**:
   - Never `Disallow: /api/` or `/scenarios/` in `robots.txt` while `/demo/` fetches them client-side; suppress JSON/ZIP artifacts from search results using `X-Robots-Tag: noindex` in `_headers` instead.
4. **301 Edge Redirects for Consolidated Routes (`_redirects`)**:
   - Whenever retiring or consolidating a previously published public route (such as `/source-available/` -> `/architecture/#ai-and-upgrades` and `/faq/` -> `/#quick-answers`), emit `301` rules in `dist/static_demo/_redirects` and remove the retired URLs from `sitemap.xml`, `llms.txt`, and internal `<a href>` links.

---

## 4. Structured Data (JSON-LD), Social Cards & YMYL Trust Pages

1. **Structured Data Integrity & Visible Parity**:
   - Render visible accessible breadcrumb `<nav aria-label="Breadcrumbs"><ol>` trails (CSS pseudo-element `/` separators and `aria-current="page"`) matching `BreadcrumbList` JSON-LD on every subpage.
   - Give `/demo/` its own descriptive `<h1>` inside the visible top demo banner (never hidden in raw HTML, preventing initial-paint `CLS`) and render the brand name as a `<span>` on `/demo/`, while preserving the brand-header `<h1>` for local desktop/Docker accessibility.
   - Derive per-URL `sitemap.xml` `<lastmod>`, JSON-LD `dateModified`, and RSS `<pubDate>` values from each page's actual Git/source modification date (omitting `<lastmod>` cleanly if `.git` is absent rather than stamping one uniform date across all URLs).
   - Extract `FAQPage` JSON-LD strictly from genuine `<h3>` questions ending in `?`; mark instructional subheadings (such as OS install command blocks) as `<h4>` so non-questions never leak into `FAQPage` schema.
   - Point `Organization.logo` to the square `512×512` `icon-512.png` `ImageObject` (with `width` and `height`), not the `1200×630` social banner.
   - Populate `Article` / `TechArticle` JSON-LD with `wordCount`, `keywords` (from `guide.json`), `isAccessibleForFree`, `inLanguage`, `datePublished`, `dateModified`, `ImageObject` (`1200×630`), and `about` (`/#software`).
   - Populate `SoftwareApplication` JSON-LD with `license` (`/terms/`), `codeRepository` (`https://github.com/ebenezermoneyllc/ebenezer`), `downloadUrl`, `softwareHelp` (`/self-hosted/`), `isAccessibleForFree: True`, `inLanguage`, `featureList`, `keywords`, and `$0` `offers`.
2. **Complete Open Graph, Twitter & Brand Share Cards**:
   - Emit `og:locale`, `og:image:width`, `og:image:height`, `og:image:alt`, `twitter:card`, `twitter:title`, `twitter:description`, `twitter:image`, and `<link rel="manifest">` across all static pages including `/demo/`.
   - Keep `og-image.png` (generated via `scripts/brand/layout.py` and `scripts/build_brand_assets.py`) communicating the concrete positioning hook (`Self-Hosted, Local-First Personal Finance` / `Free Fair Source Python & SQLite · No Subscription`).
3. **Standalone Crawlable YMYL Legal Pages**:
   - Publish Privacy Policy, Terms & License, About, and Disclaimer as standalone canonical HTML pages (`/privacy/`, `/terms/`, `/about/`, `/disclaimer/`) included in `sitemap.xml` — never solely behind `#hash` SPA routes that crawlers ignore.
4. **CSP & Lint Compatibility**:
   - Exempt non-executable `<script type="application/ld+json">` alongside `application/json` in inline-script CSP AST checks (`tests/test_module_cohesion_and_dag.py`), and exempt `<link rel="alternate" type="application/rss+xml" title="...">` from hover-tooltip `title=` checks (`tests/test_static_demo_build.py`).

---

## 5. AI Search Discoverability (`llms.txt`, `robots.txt`, `TDMRep` & RSS)

1. **Complete `llms.txt`**:
   - List every core page, standalone legal page, RSS feed URL, and **100% of guides** grouped by track (never arbitrarily slice `[:8]`).
2. **3-Tier `robots.txt` Policy**:
   - Search engines, live AI search/citation retrieval, and social unfurlers (`ALLOWED_SEARCH_AND_PREVIEW_ROBOTS`): `Allow: /`.
   - Foundation-model training crawlers (`AI_TRAINING_ROBOTS`): `Allow: /` on public product pages, `Disallow: /guides/`.
   - Bulk commercial SEO and HTTP scrapers (`DISALLOWED_SCRAPER_ROBOTS`): `Disallow: /`.
3. **W3C `TDMRep` Reservation (`/.well-known/tdmrep.json`, `_headers` & Guide `<meta>`)**:
   - Emit `/.well-known/tdmrep.json` ordered narrowest-first (`"/guides/*"` with `tdm-reservation: 1` before `"/"` with `tdm-reservation: 0`), `/guides/*` `TDM-Reservation: 1` + `TDM-Policy` HTTP headers in `_headers`, and `<meta name="tdm-reservation" content="1">` on guide HTML pages, pointing `tdm-policy` to `/terms/#4-text-and-data-mining-tdm-ai-training-reservation` (while the GitHub repository's root `.well-known/tdmrep.json` and `NOTICE` reserve TDM across 100% of the repository).
4. **RSS 2.0 Feed**:
   - Generate `/guides/feed.xml` covering all guides with `<atom:link rel="self">` and link it via `<link rel="alternate" type="application/rss+xml">` in `<head>`.

---

## 6. Public Marketing Copy, Audience Calibration & Footer Order

1. **Audience-Calibrated Copy (`/` & `/retirement-tax-planner/` vs. `/architecture/`)**:
   - Keep the homepage (`/`) and `/retirement-tax-planner/` clear and approachable for non-engineer households: emphasize outcomes and plain-English capabilities (`Python & SQLite`, `automated tests`) while keeping low-level engineering jargon (`64-bit Python`, `64-bit NumPy`, `SQLite WAL`, `FastAPI single-worker`, `AST selector`, raw Git branch names or config filenames) on `/architecture/`. Guard the boundary with automated assertions in `tests/test_static_demo_build.py`.
2. **Unambiguous Public Metric Card Labels**:
   - Never use domain-colliding engineering labels on public stat cards (write **`Code Test Coverage`**, not `"Statement Coverage"` which reads like bank statements on a personal finance site).
3. **Standard Footer Reading Order**:
   - Stack static-page footers in strict order: **(1) Navigation links → (2) Educational/legal disclosure → (3) Copyright notice**.
4. **Evergreen General Site Copy (Single-Source Tax-Schedule Vintage Badges, Zero Scattered Years in Prose)**:
   - Never embed rolling calendar or statutory tax years (`"2026 U.S. retirement tax simulator"`, `"2026 OBBBA brackets"`, `"2026 Roth tax projections"`) in general marketing body prose, headings, `<title>`, `<meta name="description">`, `og:description`, `twitter:description`, `SoftwareApplication` JSON-LD, or `llms.txt` capability summaries.
   - Always preserve the two single-source statutory tax-model vintage readouts wired to `STATUTORY_TAX_MODEL_YEAR` from `ebenezer/config.py`: (1) the top-left `.brand-tax-subtitle` under the logo (`{STATUTORY_TAX_MODEL_YEAR} Tax Rules · Public Beta v...` on static pages and `<YEAR> Tax Rules` on `/demo/`), and (2) the `"Tax schedules"` row (`<YEAR> IRS / SSA / CMS`) inside the App Bar `"Data status"` popover on `/demo/`.
   - Outside those single-source tax-model indicators, restrict calendar years on `ebenezermoney.com` strictly to four durable or factual contexts: (a) legal copyright notices and policy effective dates (`Copyright © 2026 Ebenezer Money LLC`, `Effective Date: December 2026`); (b) explicit `"As of <Month Year>"` competitor-comparison datestamps on `/compare/` and dated founder announcement badges (`/fair-source/`); (c) guide/article publication metadata (`Updated YYYY-MM-DD`, ISO `datePublished`/`dateModified`, RSS `<pubDate>`) and empirical historical market data windows (`1928–2026`, `1953–2026`); and (d) permanent statutory enactment or sunset years fixed in legislation (`P.L. 119-21` `post-2028` / `post-2029` sunsets, `pre-2020` inherited IRAs), enforced in `tests/test_static_demo_build.py`.

---

## 7. Build, Preview & Pre-Publish Verification Workflow

1. **Local Rebuild & Zero-Backend Preview**:
   ```bash
   .venv/bin/python scripts/build_static_demo.py --site-url https://ebenezermoney.com
   .venv/bin/python -m http.server 8090 --bind 127.0.0.1 --directory dist/static_demo
   ```
   - Note: Python's `http.server` serves `Last-Modified` without `Cache-Control: no-store`, so hard-reload (`Cmd+Shift+R`) in the browser after local rebuilds to bypass browser cache.
2. **Pre-Publish Verification Gate**:
   - Run `.venv/bin/python scripts/run_affected_tests.py --gui` (verifying `tests/test_static_demo_build.py`, `tests/e2e/test_e2e_static_demo.py`, `tests/test_module_cohesion_and_dag.py`, and `tests/test_license_compliance.py`).
   - Confirm `0` broken internal links/anchors across all generated HTML files, `max <title> ≤ 65`, `max <meta description> ≤ 160`, `/demo/index.html < 512 KB`, `404.html` excluded from `sitemap.xml`, `27/27` guides in both `guides/feed.xml` and `llms.txt`, and `100%` of `FAQPage` questions ending with `?`.
