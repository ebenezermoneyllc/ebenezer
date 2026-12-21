---
name: visual_guidelines
description: Visual token system, non-overlapping color palettes, scoped form and toolbar sizing, tabular ISO typography, mobile-safe popovers, and accordion layout standards for Ebenezer Money.
---

# Visual Design System, Color Tokens & Responsive Layout Guidelines

I maintain this skill to govern Ebenezer Money's visual token pipeline, categorical palette separation, form and toolbar sizing, tabular typography, and mobile-safe interactive components across all dashboard tabs.

---

## 1. Single-Source Visual Token System (`ebenezer/viz_config.py`)

1. **Authoritative Python Token Source**:
   - I define every color, opacity, font stack, border radius, and chart sizing default in [`ebenezer/viz_config.py`](../../../ebenezer/viz_config.py) (`SEMANTIC_TOKENS`, `TAX_BUCKET_TOKENS`, `ASSET_CLASS_TOKENS`, `CASH_FLOW_TOKENS`, `STRATEGY_SLOT_TOKENS`, `CONE_TOKENS`, `CHART_DEFAULTS`).
   - [`ebenezer/main.py`](../../../ebenezer/main.py) injects `render_viz_css_vars()` into `<head>` before `/static/css/styles.css`, injects `build_viz_config_payload()` as `window.EBENEZER_VIZ_CONFIG`, and exposes the same payload at `GET /api/viz-config` and `GET /api/runtime-config`.

2. **Zero Raw Hex Literals in JavaScript & Non-Root CSS**:
   - Modular scripts under [`ebenezer/static/js/`](../../../ebenezer/static/js/) MUST read colors, alphas, and chart defaults from `window.EBENEZER_VIZ_CONFIG` (and `WC.rgba` in `eb_core.js` / `hex_to_rgba` in `viz_config.py`) rather than embedding raw hex literals (`#1a73e8`, `#fff`) or hardcoded chart `rgba(...)` strings.
   - [`ebenezer/static/css/styles.css`](../../../ebenezer/static/css/styles.css) wraps fallback defaults inside `:where(:root)` (specificity `(0, 0, 0)`) so injected `:root` custom properties always control live cascade values, and every color rule outside `:where(:root)` references `var(--eb-*)`.

---

## 2. Non-Overlapping Color Palette Roles

1. **Mutually Disjoint Categorical Domains**:
   - `TAX_BUCKET_TOKENS` (`traditional`, `roth_hsa`, `hsa`, `taxable`, `cash`, `home_other`, `liabilities`, `beneficiary_ira`), `ASSET_CLASS_TOKENS` (`stock`, `bond`, `cash`, `other`), and `STRATEGY_SLOT_TOKENS` (`slot_1` through `slot_5`) share zero hex colors across domains so adjacent Overview donuts and multi-portfolio charts remain visually unambiguous.
   - `CASH_FLOW_TOKENS` assigns internally unique hex values for Sankey inflow sources (including `beneficiary_draw`, `qcd`, and `external_retirement_contributions`), central hub, spending categories, net savings, taxes, healthcare costs, Roth conversions, and RMDs, computing translucent ribbon fills dynamically with `WC.rgba(..., charts.sankey_link_alpha)`.

2. **Ebenezer Money Band & Trajectory Semantics**:
   - `CONE_TOKENS` pairs translucent outer (`10th–90th`) and inner (`25th–75th`) uncertainty cones (`α = 0.28` and `α = 0.46`) with distinct median (`p50_median`), optimal plan (`optimal_plan`), no-conversion (`naive_plan`), shock stress lines, `$1,000` visual depletion floor (`SURVIVAL_FLOOR_DOLLARS`), and Time-to-FI chart tokens (`target_fi_line`, `hist_bar_fill`, `hist_not_reached_fill`, `hist_p10_line`, `hist_p50_line`, `hist_p90_line`).
   - **Zero Title / Legend Collision on Plotly Panels**: Render multi-series panel titles as HTML headings (`.mosaic-panel-title`) above `.plotly-chart-host` rather than placing both Plotly `layout.title` and a multi-row horizontal `legend` inside the same `margin.t` band so wrapped legends never overlap titles at any viewport width.
   - **Log-Scale Floor Applies Strictly to the Y-Axis, Never to Trace Data**: Never clamp positive trace data arrays with `Math.max(LOG_FLOOR, num)` on logarithmic Plotly money charts. Compute `yaxis.range[0]` from the axis floor while passing unmodified positive values (`num > 0`) so lines below the axis minimum clip cleanly off the bottom edge instead of flattening into a fake horizontal line. For `$0` values (`log10(0)` is undefined), drop standalone line traces off the bottom edge on the single depletion transition year (`prev > 0 ? dropY : null`) and use `dropY` strictly on `fill: "tonexty"` shaded polygon bounds so band polygons stay continuous without distorting active data.

---

## 3. Form Scoping, Toolbar Sizing & Tabular ISO Typography

1. **Scoped Form Widths, CSS `subgrid` Alignment, Single-Box Comboboxes & `<search>` Toolbars**:
   - Never apply `inline-size: 100%` to bare `input`, `select`, or `textarea` selectors globally.
   - Scope full-width stretching strictly to `.form-field > input`, `.form-field > select`, `.form-field > textarea`, `.tx-split-row`, and `.ai-prompt-details textarea`, using `grid-template-rows: subgrid` (`grid-row: span 3` for label / control / hint) on multi-column `.form-grid > .form-field` so sibling input tops align to `0px`, adding `.form-grid-wide-selects` (`minmax(min(100%, 295px), 1fr)`) whenever a `.form-grid` contains descriptive `<select>` labels (`> ~22` chars) so `768px` tablet viewports never clip option text, pairing all category pickers as single-box ARIA `role="combobox"` controls, and collapsing 2-column `.accum-dual-grid` to 1-column under `@container widget-card (inline-size < 720px)` and `@media (max-width: 859px)`.
   - Separate `<search>` filter toolbars cleanly from header action buttons, keeping toolbar controls sized at `inline-size: auto; min-inline-size: 0; max-inline-size: 100%;` on desktop and wrapping cleanly on narrow viewports.

2. **Tabular Numbers & Non-Wrapping Register ISO Dates**:
   - Apply `font-variant-numeric: tabular-nums` on numeric table columns (`.num-col`), donut center readouts, sparkline cards, and comparative scorecard tables.
   - Enforce `white-space: nowrap; font-variant-numeric: tabular-nums; overflow-wrap: normal; word-break: normal; max-inline-size: none;` on `.register-date-cell` and register first-column ISO date cells (`YYYY-MM-DD`) so dates never wrap onto two lines.

3. **Repository-Wide Numerical Display Precision Standard**:
   - **Integer Dollars (`0` decimals)**: Format all balances, cash flows, taxes, net worth, position values, and signed drift/unrealized `$` deltas (`fmtCurrency`, `fmtSignedCurrency`) as whole integers (`$1,245,000`, `+$4,251`).
   - **Exact Cents (`2` decimals)**: Restrict `2`-decimal currency (`fmtCurrencyExact`, `fmtSignedCurrencyExact`, `$1,432.67`) strictly to individual `Accounts` transaction/split register rows, statement `Reconcile` balance checks, and per-share security prices (`$/sh`).
   - **`1` Decimal (`0.1%` / `0.1 yrs`)**: Format all portfolio and projection returns (`CAGR`, `nominal`, `real`, `r₀`), volatility `σ`, max drawdowns, unrealized gain `%`, withdrawal/savings/RMD/tax/allocation/drift/survival rates, fractional year durations (`18.4 yrs`, `6.4 yrs`), 10-year Roth multipliers (`1.3×`), and IRS Table III / SEPP life factors (`26.5`) to `1` decimal place (preserving exact user-typed digits inside editable `<input>` fields).
   - **`2` Decimals (Basis-Point & Ratio Exceptions)**: Keep `2` decimals strictly on `Sharpe` and `Sortino` ratios (`0.86`) and live **Market & Holdings Today** quotes, Treasury yields (`^IRX`, `^TNX`), and daily changes (`4.35%`, `-0.04 pts`, `+$1.42 (+0.42%)`).
   - **Shares & Ages**: Format share quantities up to `4` decimals with trailing zeros trimmed (`100`, `14.5238`); format ages and calendar years as integers (`Age 54`, `2032`, plus `59½`).
   - **Explicit Per-Person vs. Total Household Units on Shared Inputs**: Any monetary input in a shared household section whose quotes are commonly read per person (such as ACA Silver benchmark premiums) MUST specify `(total household, $/yr)` or `(per person, $/yr)` directly in its `<label>` and render a live `.field-hint` (`aria-describedby`) showing the derived breakdown as the user edits.

4. **Constant Settings Controls: Disable-in-Place Over Mode-Driven Hiding**:
   - I keep `Settings` and `Projections` What-If controls at constant grid positions instead of hiding, removing, or swapping fields on work-status, planning-mode, age, pension, spending-policy, bootstrap, or polling switches.
   - Mode-inactive controls remain visible in place with native `disabled`, a `.is-mode-inactive` wrapper style (using a dashed muted surface on grouped guardrail fields), static `<select>` option labels (`≤ 24` chars, disabling inapplicable options rather than hiding or renaming them), and a live `aria-describedby` `.field-hint` explaining why the control is inactive or displaying the solved/implied readout.
   - On `Settings`, I reserve `hidden` strictly for the two structural disclosures (the second-person grid when modeling a 1-person household, and the custom risk-off ETF symbol input unless the custom option is selected), and house **Starting Cash-Flow Estimates** inside an always-present `<details class="eb-accordion">` (`<span>`-only `<summary>`) that auto-opens while register history is below threshold and auto-collapses once register history reaches threshold.
   - Profile serialization reads control values and checkbox states directly rather than `FormData` so disabled saved values round-trip intact across `PATCH /api/profile` while inactive controls skip draft validation errors.

---

## 4. Mobile-Safe Popovers, Accordions & Viewport Rules

1. **Tap-Friendly `ⓘ` Popovers Instead of `title`-Only Tooltips**:
   - Every contextual explanation button uses `.info-popover-btn` paired with a native `popover="auto"` `.eb-popover` container (`popovertarget="..."`) so mobile touch users and keyboard users can open and dismiss explanations reliably without relying on desktop hover `title` attributes.

2. **Native `<details class="eb-accordion">` & `<dialog>` Modals**:
   - Collapsible secondary sections use `<details class="eb-accordion">` with `.eb-accordion-body`.
   - Never use `100vw` in CSS rules, keep the `hidden` attribute forced to `display: none !important`, and verify `0px` horizontal overflow and zero `<select>` text clipping across `375×812`, `430×932`, `768×1024`, and `1440×960` viewports.

---

## 5. Brand Assets (Logo, Favicon & App Icons)

1. **Generated, Never Hand-Edited**:
   - Every file in [`ebenezer/static/brand/`](../../../ebenezer/static/brand/) comes from [`scripts/build_brand_assets.py`](../../../scripts/build_brand_assets.py). I regenerate with `.venv/bin/python scripts/build_brand_assets.py` (or `--check` to detect drift); [`tests/test_brand_assets.py`](../../../tests/test_brand_assets.py) fails when committed files differ byte-for-byte from the generator.
   - The primary mark is Concept 1 **Fan Cone** (header `<img class="brand-mark">` + lockups); Concept 3 **App Tile** (white fan on a `p50_median` → `band_inner_fill` gradient tile) covers `favicon.svg`, `favicon.ico`, apple-touch, PWA, and maskable icons, with a small-size tile variant for rasters `≤ 32 px`.

2. **Single Geometry Source & Token Colors**:
   - Mark paths, variant opacities, and stroke widths live in [`scripts/brand/geometry.py`](../../../scripts/brand/geometry.py); lockup spacing, the Open Graph card, and the review sheet live in [`scripts/brand/layout.py`](../../../scripts/brand/layout.py). SVG and PNG output walk the same data, and every color resolves from `viz_config` tokens (zero hex literals in the pipeline).
   - The wordmark uses Roboto `2.138` (`Apache-2.0`, vendored in `scripts/brand/fonts/`): `Wealth` in Medium (`500`) colored `text_main`, `Cone` in Bold (`700`) colored `p50_median` (`on_accent` / `band_outer_fill` on dark), emitted as stdlib-only vector outlines.
