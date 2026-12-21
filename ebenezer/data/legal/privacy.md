# Privacy Policy

*Effective Date: December 2026 — Operated by Ebenezer Money LLC ([https://ebenezermoney.com](https://ebenezermoney.com))*

Ebenezer Money LLC respects your financial privacy by design. Ebenezer Money is architected as local-first desktop and self-hosted software so your household financial records remain on hardware you own and control.

## 1. 100% Local SQLite Storage on Your Device

All household accounts, register transactions, split lines, cost basis lots, spending categories, big-purchase schedules, portfolio strategies, and profile settings are stored locally on your own computer in open SQLite databases (`~/Library/Application Support/Ebenezer Money/files/*.db` on macOS, `%LOCALAPPDATA%\Ebenezer Money\files\*.db` on Windows, and `~/.ebenezer/files/*.db` on Linux).

**Ebenezer Money LLC operates zero cloud account databases and never collects, transmits, or stores your personal registers, account numbers, balances, or tax assumptions on external servers.**

When you explore the public interactive demo on `ebenezermoney.com`, sample calculations use non-personal illustrative fixtures without saving personal account registers to any cloud database.

## 2. Zero Analytics, Tracking, or Advertising Cookies

Ebenezer Money embeds **zero** third-party analytics trackers, **zero** advertising pixels, **zero** session-recording scripts, and **zero** tracking or marketing cookies. Your financial planning activity is never profiled, monetized, or shared with data brokers.

## 3. Strictly Read-Only Financial Scope

Ebenezer Money is strictly a read-only organization and simulation tool:

* **Zero Trade or Transfer Access:** Ebenezer Money contains zero brokerage trade-execution APIs and zero ACH, wire, or funds-transfer capabilities.
* **Local Statement Parsing:** Downloaded bank and brokerage statements (`CSV`, `TSV`, `OFX`, `QFX`) and exports from Quicken or Moneydance are parsed 100% locally on your machine. Ebenezer Money never asks for your bank or brokerage login credentials.

## 4. Network Transparency & External Market Feeds

When running locally, Ebenezer Money makes outbound HTTPS requests only for market quotes or optional read-only sync features that you control:

* **Public Yahoo Finance Quotes & Treasury Yields:** Ebenezer Money bundles immutable `1934–1999` 3-month Treasury yields locally (`pre2000_tb3ms_yields.json`) and requires zero market-data API keys. Unless you set `Refresh prices` to `Only when I press Refresh` and `Intraday quote refresh (market hours)` to `Manual only (on Refresh)` in Settings, your local Ebenezer Money process downloads public end-of-day price bars and `2000+` 13-week Treasury yields (`^IRX`) from Yahoo Finance for ticker symbols in your holdings, strategies, and market strip. Private synthetic identifiers and account balances are stripped locally and never sent in market data requests.
* **Optional SimpleFIN Bridge:** If you choose to paste a read-only SimpleFIN token or access link in Settings, your local Ebenezer Money instance connects directly from your machine to SimpleFIN over HTTPS to pull read-only transaction activity.
* **Website Hosting Logs:** Standard HTTPS requests to `ebenezermoney.com` may generate routine web server security logs (such as IP address, user-agent string, and timestamp) strictly for abuse prevention and service reliability.

## 5. Open Data Ownership & Portability

Your financial records belong to you at all times. You can inspect your local SQLite `.db` files directly or export your complete household archive to documented `ebenezer_backup_v1` JSON and `CSV` formats whenever you choose, with zero lock-in.

## 6. Licensing, Trademarks & Contact Information

Ebenezer Money source code is published by **Ebenezer Money LLC** (`Copyright © 2026 Ebenezer Money LLC`) under the **Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`)** at [https://github.com/ebenezermoneyllc/ebenezer](https://github.com/ebenezermoneyllc/ebenezer), with the **Ebenezer Money** name and brand marks reserved under `TRADEMARKS.md`.

For any questions regarding this Privacy Policy, contact Ebenezer Money LLC at [support@ebenezermoney.com](mailto:support@ebenezermoney.com).
