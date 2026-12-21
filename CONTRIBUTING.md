# Contributing to Ebenezer Money

Thank you for checking out the source code and helping keep Ebenezer Money accurate.

## Pull Request Scope

Contributions are open to any GitHub account, including pseudonymous contributors, within a clear scope:

* **Bug fixes are welcome anytime.** If you find a broken bank CSV/OFX parser edge case, a statutory tax threshold bug (with an IRS, Medicare, or state revenue citation), a UI regression, or a documentation error, feel free to open a pull request directly.
* **New features require an approved Issue first.** Before writing code for a new feature, tab, schema change, or dependency, open a [Feature Request Issue](https://github.com/ebenezermoneyllc/ebenezer/issues/new/choose) describing the problem and wait for maintainer sign-off. Unsolicited feature pull requests will be closed so neither of us wastes review effort.

Never include real bank statements, account numbers, personal `.db` files, or SimpleFIN tokens in Issues, tests, or pull requests. Use synthetic test data only.

## Pull Request Quality Bar

Every pull request must meet five checks before review:

1. **Focused diff:** Keep each pull request scoped to one bug fix or one approved Issue. Do not bundle unrelated formatting sweeps or dependency upgrades.
2. **Hermetic regression tests:** Add or update `pytest` tests in `tests/` (isolated to `tmp_path` with zero live network calls) that fail before your change and pass after it.
3. **Documentation sync:** Update `DESIGN.md` or `docs/*.md` when user-facing behavior, backup JSON schemas, CSV import rules, or tax specifications change.
4. **Clean static checks & local test pass:** Run both commands locally before opening the PR:
   ```bash
   .venv/bin/python -m autoflake --check --recursive --remove-all-unused-imports --ignore-init-module-imports ebenezer scripts tests
   .venv/bin/python scripts/run_affected_tests.py
   ```
   If your change touches `ebenezer/templates/` or `ebenezer/static/`, run `.venv/bin/python scripts/run_affected_tests.py --gui` as well.
5. **Personal line-by-line verification:** Whether you write code manually or with AI coding tools, you must personally read, run, and verify every line of your diff and every test assertion before submitting. Unverified AI-generated pull requests will be closed without review.

All pull requests must also pass the `.github/workflows/ci.yml` GitHub Actions suite and respect the third-party SPDX permissive license allowlist enforced by `tests/test_license_compliance.py` (no `GPL`, `AGPL`, `LGPL`, `SSPL`, or non-commercial dependencies).

## Maintainer & Commit Access

Ebenezer Money is maintained by Ebenezer Money LLC. Because users trust this codebase with local household financial records, repository write and merge access is strictly by invitation only. Maintainer invitations require both a sustained track record of merged pull requests and a verifiable real-world professional identity (an established public GitHub history linked to a verifiable professional profile such as LinkedIn).

## Contributor License Grant

By submitting a pull request, patch, or other contribution to this repository, you confirm that you have the legal right to submit the contribution and you grant **Ebenezer Money LLC** (and its successors and assigns) a perpetual, worldwide, non-exclusive, royalty-free, irrevocable license under all applicable copyrights and patents to use, copy, modify, prepare derivative works of, publicly display, distribute, sublicense, and relicense your contribution as part of Ebenezer Money under `FSL-1.1-ALv2`, Apache License 2.0, or any other open-source, source-available, or commercial license terms chosen by Ebenezer Money LLC.
