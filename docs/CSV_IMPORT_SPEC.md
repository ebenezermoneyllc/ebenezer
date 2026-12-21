# Ebenezer Money CSV & TSV Statement Import Specification (Bank, Brokerage & Multi-Account)

I built Ebenezer Money's tabular importer ([`ebenezer/ingestion.py`](../ebenezer/ingestion.py)) to enforce an atomic contract across comma-separated (`.csv`) and tab-delimited (`.tsv` / `.txt`) exports: either 100% of the non-blank rows in a file parse cleanly, or the import aborts before writing a single account or SQLite transaction row and returns exact 1-based line numbers for every offending cell.

> **3-Minute Statement Balance Alternative**: You do not need to import years of historical CSVs on Day 1. Add your accounts on the **Accounts** tab, click **Set opening balances…** to enter today's starting cash, ticker share counts, and cost basis from your current statements, enter Starting Cash-Flow Estimates or a planned retirement budget in **Settings → Profile & Tax Details**, and import `.qfx`/`.ofx` or `.csv`/`.tsv` files going forward.

---

## 1. Canonical CSV & TSV Schemas

UTF-8 (with or without BOM) comma-separated (`.csv`) or tab-delimited (`.tsv` / `.txt`) text with a header row on **Line 1**. `_detect_csv_delimiter()` automatically inspects unquoted tabs (`\t`) vs. commas (`,`) across the header and initial data rows so Moneydance, Quicken, YNAB, and Monarch exports load directly into **Match CSV / TSV Columns & Preview Import** without manual file conversion.

### A. Single-Account Bank, Checking, Savings & Credit-Card Statements

```csv
Date,Payee,Amount,Category,Memo,External_ID,Recurrence_Years
2026-10-01,Employer Direct Deposit,8250.00,income,Biweekly salary,PAY-20261001,0
2026-10-04,Local Grocery Market,-214.65,groceries,Weekly produce,TX-88412,0
2026-10-15,Roof Replacement Contractor,-24000.00,capex,20-yr roof replacement,CHK-1092,20
```

### B. Single-Account Brokerage Trade & Dividend Statements

```csv
Date,Action,Ticker,Shares,Price,Fee,Amount,Payee,Memo,External_ID
2026-10-02,Buy,VTI,20,250.00,0.00,-5000.00,Buy 20 VTI,Quarterly ETF purchase,TRD-101
2026-10-18,Reinvest Dividend,VTI,1.425,252.10,0.00,0.00,VTI DRIP,Dividend reinvestment,TRD-102
2026-11-03,Sell,VTI,5,258.00,1.00,1289.00,Sell 5 VTI,Partial trim,TRD-103
```

### C. Multi-Account Bulk Exports (`Account` + Optional `Account_Type`)

Select **Multiple accounts (match or create from Account column)** in the account selector to import an entire Monarch, YNAB, or Quicken export in one upload:

```csv
Date,Account,Account_Type,Payee,Amount,Category,Action,Ticker,Shares,Price
2026-10-01,Primary Checking,checking,Direct Deposit,6400.00,income,,,,
2026-10-03,Rewards Card,credit_card,Grocery Market,-184.20,groceries,,,,
2026-10-10,Primary Checking,checking,Transfer to Rewards Card,-184.20,transfer,,,,
2026-10-10,Rewards Card,credit_card,Transfer from Primary Checking,184.20,transfer,,,,
2026-10-12,Roth IRA,roth,Buy VTI,-2500.00,investment,Buy,VTI,10,250.00
```

---

## 2. Mapped Columns (`accounts.csv_column_mapping_json`)

You can name columns directly or map your institution's custom headers once per account in the **Match CSV / TSV Columns & Preview Import** dialog:

* **Date (`date_col`)**: Accepted formats include `YYYY-MM-DD` (canonical), `MM/DD/YYYY`, `MM/DD/YY`, `YYYY/MM/DD`, `DD-Mon-YYYY` (`15-Oct-2026`), `Mon DD, YYYY`, or compact `YYYYMMDD`.
* **Account & Account Type (`account_col`, `account_type_col`)**: Optional multi-account routing columns. Existing accounts match case-insensitively by `name`; missing accounts are created automatically after 100% of rows pass pre-commit validation. Accepted `Account_Type` values include canonical codes (`checking`, `savings`, `cash`, `taxable`, `traditional`, `roth`, `hsa`, `credit_card`, `loan`, `other_asset`) and common aliases (`401k`, `IRA`, `Roth IRA`, `Brokerage`, `Visa`, `Mortgage`). When `Account_Type` is omitted on a new account, Ebenezer Money infers the type from security activity (`taxable`) or account-name cues (`roth`, `traditional`, `hsa`, `credit_card`, `loan`, `savings`, defaulting to `checking`).
* **Description / Payee (`payee_col`)**: Merchant, employer, or trade note. For brokerage rows with a valid `Ticker`, Ebenezer Money automatically supplies a descriptive payee (`Buy VTI`, `Sell VTI`) if the payee cell is blank.
* **Cash Amount** — Either:
    1. **Signed Amount (`amount_col`)**: Negative for payments/buys (`-214.65` or `($214.65)`), positive for deposits/sells (`8250.00`). Enable **Flip amount signs** (`invert_sign: "true"`) for credit-card exports where purchases appear as positive numbers.
    2. **Split Debit / Credit (`debit_col` + `credit_col`)**: Computed as `abs(Credit) - abs(Debit)`.
    3. **Derived from Share × Price ± Fee**: For `buy` / `sell` rows where `Amount` is omitted, Ebenezer Money computes cash impact from `-(abs(Shares) × Price + Fee)` on buys and `+(abs(Shares) × Price - Fee)` on sells.
* **Brokerage Columns (`tx_type_col`, `ticker_col`, `shares_col`, `price_col`, `fee_col`)**:
    * Recognizes common brokerage action strings (`Buy`, `Bought`, `You Bought`, `Sell`, `Sold`, `Reinvest`, `DRIP`, `Transfer In`, `Receive`, `Stock Split`, `Dividend`, `Interest`).
    * **Per-Account Negative-Share Pre-Import Warning**: If an imported partial-window file sells more shares of a ticker than exist in that specific account's register plus earlier rows in the file, preview and import return an explicit warning guiding you to use **Reconcile** to enter your opening share count.
* **Optional Metadata (`category_col`, `memo_col`, `external_id_col`)**: Category, memo note, and institution reference ID (`FITID` / `Reference`).

---

## 3. Atomic Validation, Transfer Matching & SHA-256 Deduplication

1. **Zero Silent Row Skipping & Pre-Commit Account Atomicity**: Blank trailing lines are ignored, while any non-blank row with a missing/invalid date, malformed numeric cell, or conflicting `Account_Type` aborts the entire import with `HTTP 400` and returns `line_errors` (`line_number`, `column`, `raw_value`, `message`) before creating any accounts or transactions.
2. **Deterministic SHA-256 Deduplication**: Every row computes `transactions.fingerprint` (`account_id | posted_date | amount_cents | normalized_payee | external_id | tx_type | ticker | shares_micro`), skipping duplicates when re-importing overlapping statement windows.
3. **Cross-Account Transfer Matching**: Opposite-sign cash rows across accounts within `±5` calendar days automatically pair via `import_statement_transaction()` when transfer cues match—including across two accounts imported inside the same multi-account CSV/TSV file.

---

## 4. Zero-PII Local Python Converter Prompt

Never paste real account numbers, balances, or transaction history into external chatbots. Because this prompt generates a standalone local Python 3 data-conversion script (not an Ebenezer Money codebase extension), paste **only** your header row plus **one made-up example row** using the prompt below, run the returned script locally on your machine (`python3 convert_to_ebenezer.py input.csv output.csv`), verify the generated CSV locally on a synthetic fixture and with **Accounts → Import statement → Match columns & preview CSV / TSV** before importing into your household datafile. (For nested multi-account archives, see [`docs/BACKUP_JSON_SPEC.md`](BACKUP_JSON_SPEC.md).)

```text
Convert my bank/brokerage CSV or TSV export into Ebenezer Money's strict CSV format.
PRIVACY RULE: Below I am ONLY pasting the header row and ONE synthetic fake row (no real balances, names, or account numbers). Write a standalone Python 3 script (`convert_to_ebenezer.py input.csv output.csv`) using only the Python standard library (`csv`, `sys`, `datetime`) that converts a local file with these columns into exact UTF-8 CSV columns:
Date,Action,Payee,Ticker,Shares,Price,Fee,Amount,Category,Memo,External_ID

Target rules:
1. Date must be ISO `YYYY-MM-DD`.
2. Action is one of: `cash_out`, `cash_in`, `transfer`, `opening_cash`, `buy`, `sell`, `reinvest_div`, `shares_in`, `shares_out`, `stock_split` (leave Ticker/Shares/Price/Fee empty for pure cash rows; for single-sided or external transfers, use `cash_in`/`cash_out` with `Category=transfer`).
3. Payee must be non-empty text.
4. Amount must be a signed decimal number (`-125.40` for outflows/debits, `2500.00` for inflows/credits; no `$` or commas).
5. Skip blank trailing lines and fail loudly with the line number if a row cannot be parsed.
6. If my export covers multiple accounts, append optional columns `Account,Account_Type` (where `Account_Type` is one of `checking`, `savings`, `cash`, `taxable`, `traditional`, `roth`, `hsa`, `credit_card`, `loan`, `other_asset`).
7. Include a `--verify` self-check (or local verification instructions) that tests the script against a synthetic multi-row CSV fixture to confirm exact 11/13-column headers, ISO dates, signed decimal amounts, and error-line reporting before converting real files locally.

My header + 1 fake sample row:
<PASTE ONLY YOUR HEADER ROW AND 1 FAKE DUMMY ROW HERE>
```

---

## 5. Outbound CSV Export Schemas & Zero-Data Exit Converter Workflow

I expose open UTF-8 CSV exports alongside `ebenezer_backup_v1` JSON archives (`GET /api/backup/export`) and unencrypted local `files/*.db` SQLite databases so household records are never locked into Ebenezer Money.

### A. Itemized Register Export (`GET /api/export/transactions.csv`, 18 Columns)

```csv
Date,Account,Account_Type,Type,Payee,Category,Transfer_Account,Split,Ticker,Shares,Price,Fee,Amount,Running_Cash,Reconciled,Status,Memo,External_ID
2026-10-01,Primary Checking,checking,cash_in,Employer Direct Deposit,income,,,,,,,8250.00,8250.00,yes,active,Biweekly salary,PAY-20261001
2026-10-04,Primary Checking,checking,cash_out,Superstore Checkout,groceries,,1/3,,,,,-145.20,,no,active,Weekly run — Produce,TX-901
2026-10-04,Primary Checking,checking,cash_out,Superstore Checkout,household,,2/3,,,,,-75.30,,no,active,Weekly run — Supplies,TX-901
2026-10-04,Primary Checking,checking,transfer,Superstore Checkout,transfer,High-Yield Savings,3/3,,,,,-100.00,7929.50,no,active,Weekly run — Savings sweep,TX-901
```

* **1-Row-Per-Leg Split Expansion (Zero Double-Counting)**: Multi-leg split transactions (`is_split == True`) emit `K` consecutive rows labeled `1/K` through `K/K` in `Split` with **zero** parent summary row, ensuring `SUM(Amount)` across any account or filtered slice equals the exact cent-level cash change (`$0.01`).
* **Final-Leg `Running_Cash` & Split Transfer Counterparts**: `Running_Cash` is populated strictly on non-split rows and final split leg `K/K` (blank on legs `1/K` through `(K - 1)/K`). Any split leg linked to an internal transfer sets `Type = "transfer"` and populates `Transfer_Account` with the counterpart account name. Parent and leg memos combine losslessly as `"Parent — Leg"` when both are present and distinct.
* **Spreadsheet Formula-Injection Neutralization**: Text columns (`Date`, `Account`, `Account_Type`, `Type`, `Payee`, `Category`, `Transfer_Account`, `Split`, `Ticker`, `Status`, `Memo`, `External_ID`) starting with `=`, `+`, `-`, `@`, `\t`, or `\r` receive a leading `'` prefix, while numeric columns (`Shares`, `Price`, `Fee`, `Amount`, `Running_Cash`) remain unprefixed numeric values.

### B. Open Investment Holdings Export (`GET /api/export/positions.csv`, 15 Columns)

```csv
Account,Account_Type,Owner,Portfolio_ID,Ticker,Asset_Class,Shares,Avg_Cost,Cost_Basis,Last_Price,Market_Value,Day_Change,Day_Change_Pct,Unrealized_Gain,Unrealized_Gain_Pct
Taxable Brokerage,taxable,joint,primary,VTI,stock,120,200.00,24000.00,255.40,30648.00,144.00,0.47,6648.00,27.70
```

* Exports open security holdings across all non-closed household accounts and portfolios by default (or filtered by optional `portfolio_id` and `account_id` query parameters), including Average Cost basis (`Avg_Cost`, `Cost_Basis`) and mark-to-market unrealized gain.

### C. Zero-Data Outbound Python Converter Prompt

In **Settings → Data Files, Backups & Portability → Backups & Data Export**, click **ⓘ** and select **Copy zero-data AI converter prompt**. Because the prompt embeds the complete `ebenezer_backup_v1` JSON schema plus the 18-column `ebenezer_transactions.csv` and 15-column `ebenezer_positions.csv` headers directly, you can ask any LLM to generate a local Python 3 standard-library converter script (`python3 convert_from_ebenezer.py <input.json_or_csv> <output_dir>`) for Monarch Money, YNAB, Actual Budget, Quicken Classic, or Beancount **without pasting a single row or header of personal financial data**.
