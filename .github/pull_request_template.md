## Linked Issue

<!-- Required for any new feature or architectural change (`Fixes #123`). For a small, self-contained bug fix without an existing Issue, write `Small bug fix (no prior Issue)`. -->
Closes #

## Plain-English Summary

<!-- Explain the root cause, the accounting / tax / UI behavior changed, and the edge cases you tested (e.g., MFJ vs. Single filer, $0 balances, negative amounts, leap years). Cite the IRS publication, IRC section, or state form if updating statutory tax math. -->

## Verification Checklist

- [ ] **Focused scope:** This PR addresses a single bug fix or a maintainer-approved Issue, and contains zero real financial records, account numbers, or tokens.
- [ ] **Regression tests:** Added or updated hermetic `pytest` tests in `tests/` covering the change and its boundary cases.
- [ ] **Clean imports & affected tests:** Ran `.venv/bin/python -m autoflake --check --recursive --remove-all-unused-imports --ignore-init-module-imports ebenezer scripts tests` and `.venv/bin/python scripts/run_affected_tests.py` (plus `--gui` if HTML/CSS/JS changed) locally with 100% passes.
- [ ] **Human line-by-line review:** I personally read, ran, and verified every line of this diff and its test assertions (whether written manually or with AI assistance).
- [ ] **Contributor License Grant:** I have read [`CONTRIBUTING.md`](../CONTRIBUTING.md) and agree to the Contributor License Grant to Ebenezer Money LLC.
