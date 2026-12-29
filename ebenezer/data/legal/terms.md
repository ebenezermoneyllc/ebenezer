# Terms of Service & License

*Effective Date: December 2026 — Copyright © 2026 Ebenezer Money LLC.*

These Terms of Service and the **Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`)** ("Agreement") govern your access to [https://ebenezermoney.com](https://ebenezermoney.com) and your download, modification, redistribution, or local execution of the Ebenezer Money software codebase ("Software") published by **Ebenezer Money LLC** ("Licensor"), a Colorado limited liability company, at [https://github.com/ebenezermoneyllc/ebenezer](https://github.com/ebenezermoneyllc/ebenezer). By accessing `ebenezermoney.com` or downloading, copying, modifying, or using the Software, you agree to be bound by this Agreement and the full `LICENSE` text accompanying the Software.

---

## 1. Fair Source License Grant (`FSL-1.1-ALv2`) & Apache 2.0 Future License

The Software is published free of charge under the **Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`)** (`Copyright © 2026 Ebenezer Money LLC`). Subject to the conditions in `LICENSE` (including the Competing Use, Patents, Redistribution, and Trademarks clauses), Licensor grants you the right to use, copy, modify, create derivative works, publicly perform, publicly display, and redistribute the Software for any **Permitted Purpose**.

Permitted Purposes include running and modifying the Software locally (on desktop computers across `macOS`, `Windows`, and `Linux`, Docker containers, private local or VPN networks, and personal home servers or NAS devices), internal use, non-commercial education, non-commercial research, and professional services provided to a licensee using the Software in compliance with `FSL-1.1-ALv2`.

Under the **Grant of Future License** in `FSL-1.1-ALv2`, each release of the Software automatically converts to the permissive **Apache License, Version 2.0** on the second anniversary of the date that release is made available.

## 2. Competing Use Restriction

Prior to a release's two-year Apache 2.0 conversion date, you may **not** use that release for a **Competing Use**. Under `FSL-1.1-ALv2`, a Competing Use means making the Software available to others in a commercial product or hosted service that:

1. substitutes for the Software;
2. substitutes for any other product or service Licensor offers using the Software as of the date the Software is made available; or
3. offers the same or substantially similar functionality as the Software.

If you redistribute copies, modifications, or derivative works of the Software, you must include a copy of or link to the `FSL-1.1-ALv2` license and retain all copyright notices.

## 3. Trademarks, Editorial Financial Guides (`CC BY-NC-ND 4.0`) & Contributions

This Agreement and `FSL-1.1-ALv2` do not grant any right to use the **Ebenezer Money** name, wordmark, projection-cone brand icons, or `ebenezermoney.com` domain (`TRADEMARKS.md`), except as required to identify Ebenezer Money LLC as the origin of the Software and reproduce copyright notices. Public forks and unofficial builds must rebrand and may not imply endorsement by Ebenezer Money LLC. Contributions submitted to the public repository are governed by `CONTRIBUTING.md`.

The written financial guides and editorial articles in `ebenezer/data/guides/*` (and published at `https://ebenezermoney.com/guides/`) are licensed separately under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (`CC BY-NC-ND 4.0`)** (`ebenezer/data/guides/LICENSE.md`). They remain free to read locally and share unmodified for non-commercial purposes with attribution to Ebenezer Money LLC, and do not convert to the Apache License, Version 2.0 for commercial republication.

## 4. Text and Data Mining (TDM) & AI Training Reservation

Pursuant to Article 4(3) of Directive (EU) 2019/790 (Directive on Copyright in the Digital Single Market), Regulation (EU) 2024/1689 (EU AI Act), the W3C Text and Data Mining Reservation Protocol (`TDMRep`, `tdm-reservation: 1` in `.well-known/tdmrep.json` and `NOTICE`), and applicable copyright law, Licensor expressly reserves all rights with respect to automated text and data mining (TDM), bulk dataset harvesting, and foundation-model or commercial AI pre-training, fine-tuning, distillation, or synthetic-data generation:

1. on each software release in the repository prior to that release's two-year Apache License, Version 2.0 conversion date under `FSL-1.1-ALv2` (including any commercial AI training or code-generation service that constitutes or enables a Competing Use); and
2. permanently on all `CC BY-NC-ND 4.0` written financial guides and editorial articles (`ebenezer/data/guides/*` and `https://ebenezermoney.com/guides/`).

Nothing in this TDM reservation restricts your Permitted Purposes under `FSL-1.1-ALv2`. Using interactive AI coding assistants (guided by `.agents/AGENTS.md`) to inspect, test, or customize your own local copy of the Software, or connecting a local AI client over `stdio` via `python -m ebenezer --mcp` to query your own local SQLite household database, remains an authorized Permitted Purpose.

## 5. 100% Open Local Data Ownership & Non-Hostage Guarantee

Your personal financial records belong exclusively to you at all times. The Software stores your accounts, transactions, split entries, category rules, portfolio strategies, big purchases, and tax planning settings locally in open SQLite (`ebenezer.db`, `~/Library/Application Support/Ebenezer Money/files/*.db` on macOS, `%LOCALAPPDATA%\Ebenezer Money\files\*.db` on Windows, and `~/.ebenezer/files/*.db` on Linux) and provides unrestricted export to documented `ebenezer_backup_v1` JSON (`docs/BACKUP_JSON_SPEC.md`) and `CSV` formats permanently without restriction.

## 6. Local Privacy & Read-Only Financial Scope

The Software executes locally on your hardware with zero cloud transmission of your personal registers or account balances, and operates strictly in read-only mode with respect to external financial institutions (zero trade execution and zero funds-transfer capabilities).

## 7. No Financial, Tax, or Legal Advice; User Modification Responsibility; Disclaimer of Warranty & Limitation of Liability

The Software and `ebenezermoney.com` are personal financial organization, visualization, and mathematical simulation tools provided strictly for informational and educational purposes. Neither Licensor nor the Software provides personalized investment, tax, accounting, or legal advice. Consult a qualified CPA, tax attorney, or fiduciary advisor before executing tax elections, Roth conversions, Rule 72(t) distributions, Social Security claims, or investment trades. You bear sole responsibility for testing and verifying any manual or AI-generated modifications to calculations, tax rules, or importers.

TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW, THE SOFTWARE AND WEBSITE ARE PROVIDED "AS IS" AND "AS AVAILABLE," WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING WITHOUT LIMITATION WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE, ACCURACY OF TAX, LEGAL, OR MARKET DATA, OR NON-INFRINGEMENT.

IN NO EVENT SHALL EBENEZER MONEY LLC BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL, INVESTMENT, OR TAX DAMAGES ARISING OUT OF OR RELATED TO YOUR USE OF OR INABILITY TO USE THE SOFTWARE OR WEBSITE, EVEN IF INFORMED OF THEIR POSSIBILITY IN ADVANCE, AND LICENSOR'S TOTAL CUMULATIVE LIABILITY UNDER THIS AGREEMENT SHALL NOT EXCEED USD $0.00 (OR ANY AMOUNT ACTUALLY PAID BY YOU TO LICENSOR FOR THE SOFTWARE).

## 8. Governing Law

This Agreement and any dispute arising out of or relating to the Software or `ebenezermoney.com` are governed by and construed in accordance with the laws of the State of Colorado, without regard to its conflict-of-law principles.

## 9. Contact Information

For licensing, trademark, legal, or support inquiries, contact **Ebenezer Money LLC** at [support@ebenezermoney.com](mailto:support@ebenezermoney.com).
