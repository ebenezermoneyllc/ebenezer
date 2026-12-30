/**
 * Ebenezer Money Statement Import, CSV Mapper, Migration & SimpleFIN Dialogs (`accounts/import_dialogs.js`)
 */

(function () {
  "use strict";

  const WC = window.WC;
  if (!WC) {
    throw new Error("eb_core.js must load before accounts modules");
  }

  const A = (WC.accounts = WC.accounts || {});
  const {
    currency: fmtCurrency,
    currencyExact: fmtCurrencyExact,
    signedCurrencyExact: fmtSignedCurrency,
    shares: fmtShares,
    escapeHtml,
  } = WC.fmt;
  const {
    withGlobalBusy,
    confirmDestructiveAction,
    openAppDialog,
    closeFormDialog,
    showFormError,
    showNotice,
    runUiAsync,
    renderThreeMinuteQuickStartHtml,
    renderWidgetCard,
    syncSharedSelects,
  } = WC.ui;
  const {
    INVESTMENT_ACCOUNT_TYPES,
    INDIVIDUAL_ONLY_ACCOUNT_TYPES,
    TAX_SHELTERED_REGISTER_ACCT_TYPES,
    SECURITY_TX_TYPES,
    RETIREMENT_DISTRIBUTION_SPLIT_CATS,
    REGISTER_CATEGORY_BUCKETS,
    ACCOUNT_TYPE_LABELS,
    txTypeLabel,
    txTypePillClass,
    txCategoryLabel,
    buildOwnerOptionsHtml,
  } = WC.domain;
  const S = A.state;

  function getCanonicalZeroPiiPrompt() {
    const rtPrompt = WC.defaults?.()?.zero_pii_ai_prompt;
    if (typeof rtPrompt === "string" && rtPrompt.trim()) {
      return rtPrompt;
    }
    return "";
  }

  function formatMatchedTransfersSuffix(res) {
    return res && res.matched_transfers > 0
      ? ` · ${res.matched_transfers} transfer${res.matched_transfers === 1 ? "" : "s"} linked`
      : "";
  }

  function setupArchivePreviewDialog() {
    const dialog = document.getElementById("archive-preview-dialog");
    if (!dialog || dialog.__wcBound) return;
    dialog.__wcBound = true;

    const summaryEl = document.getElementById("archive-preview-summary");
    const errEl = document.getElementById("archive-preview-error");
    const modeSelect = document.getElementById("archive-preview-import-mode");
    const modeHint = document.getElementById("archive-preview-mode-hint");
    const newNameWrap = document.getElementById("archive-preview-new-name-wrap");
    const newNameInput = document.getElementById("archive-preview-new-name");
    const searchInp = document.getElementById("md-preview-search");
    const countBadge = document.getElementById("md-preview-selected-count");
    const tbody = document.getElementById("md-preview-tbody");
    const btnSelectAll = document.getElementById("btn-md-select-all");
    const btnSelectActive = document.getElementById("btn-md-select-active");
    const btnSelectNone = document.getElementById("btn-md-select-none");
    const btnConfirm = document.getElementById("btn-confirm-md-import");
    let LAST_ARCHIVE_PREVIEW_DATA = null;

    function syncArchiveDestinationUi() {
      const curMode = String(
        modeSelect?.value || S.PENDING_MD_IMPORT_OPTIONS?.import_mode || "replace_accounts"
      );
      const curNewName = String(
        newNameInput?.value || S.PENDING_MD_IMPORT_OPTIONS?.new_datafile_name || "Imported Household"
      ).trim();
      if (!S.PENDING_MD_IMPORT_OPTIONS) {
        S.PENDING_MD_IMPORT_OPTIONS = {};
      }
      S.PENDING_MD_IMPORT_OPTIONS.import_mode = curMode;
      S.PENDING_MD_IMPORT_OPTIONS.new_datafile_name = curNewName || "Imported Household";
      if (newNameWrap) {
        newNameWrap.hidden = curMode !== "new_file";
      }
      if (modeHint) {
        modeHint.textContent =
          curMode === "new_file"
            ? "Creates an isolated data file in the top App Bar without modifying your active file."
            : curMode === "merge"
            ? "Merges selected accounts and entries into your active data file while skipping duplicates."
            : "Replaces accounts and entries while keeping your profile, portfolios, Big Purchases, and rules.";
      }
      if (summaryEl && LAST_ARCHIVE_PREVIEW_DATA) {
        const previewData = LAST_ARCHIVE_PREVIEW_DATA;
        const activeDfName = String(
          WC.state.payload?.datafiles?.active_display_name || "My Household"
        );
        const keepRules = Boolean(S.PENDING_MD_IMPORT_OPTIONS?.preserve_category_rules);
        const rulesNote = keepRules
          ? "keeping category tiers & payee rules"
          : "resetting category tiers & payee rules";
        const destNote =
          curMode === "new_file"
            ? ` · <strong>Destination:</strong> New data file "${escapeHtml(
                curNewName || "Imported Household"
              )}"`
            : curMode === "merge"
            ? " · <strong>Destination:</strong> Merge into active file (skipping duplicates)"
            : ` · <strong>Destination:</strong> Replace accounts in "${escapeHtml(
                activeDfName
              )}" (replaces accounts and entries while keeping your profile, portfolios, Big Purchases, and ${escapeHtml(
                rulesNote
              )})`;
        summaryEl.innerHTML = `
          <strong>Found ${previewData.total_account_count} archive accounts:</strong>
          <strong>${previewData.active_account_count}</strong> active (pre-selected) and
          <strong>${previewData.inactive_or_hidden_count}</strong> marked inactive or hidden${destNote}.
          Choose which accounts to import, confirm owners and types, then click Import.
        `;
      }
    }

    function updateSelectedCountAndButtons() {
      const totalCnt = S.PENDING_MD_PREVIEW_ROWS.length;
      const activeCnt = S.PENDING_MD_PREVIEW_ROWS.filter((r) => r.is_active_visible).length;
      const selectedCnt = S.PENDING_MD_PREVIEW_ROWS.filter((r) => r.selected).length;

      if (countBadge) countBadge.textContent = `${selectedCnt} of ${totalCnt} selected`;
      if (btnSelectAll) btnSelectAll.textContent = `Select all (${totalCnt})`;
      if (btnSelectActive) btnSelectActive.textContent = `Active only (${activeCnt})`;
      if (btnConfirm) {
        btnConfirm.disabled = selectedCnt === 0;
        btnConfirm.textContent =
          selectedCnt > 0
            ? `Import ${selectedCnt} selected account${selectedCnt === 1 ? "" : "s"}`
            : "Select at least 1 account";
      }
    }

    function renderMdPreviewTable() {
      if (!tbody) return;
      const q = S.MD_PREVIEW_SEARCH_QUERY.trim().toLowerCase();
      const visible = S.PENDING_MD_PREVIEW_ROWS.filter((r) => {
        if (!q) return true;
        return `${r.name} ${r.institution} ${(r.visibility_badges || []).join(" ")}`
          .toLowerCase()
          .includes(q);
      });

      if (visible.length === 0) {
        tbody.innerHTML = '<tr><td colspan="8">No accounts match your search filter.</td></tr>';
        updateSelectedCountAndButtons();
        return;
      }

      tbody.innerHTML = visible
        .map((r) => {
          const badgesHtml =
            (r.visibility_badges || []).length > 0
              ? (r.visibility_badges || [])
                  .map((b) => `<span class="badge-amber">${escapeHtml(b)}</span>`)
                  .join(" ")
              : `<span class="badge-green">Active</span>`;

          const typeOpts = Object.entries(ACCOUNT_TYPE_LABELS)
            .map(
              ([val, lbl]) =>
                `<option value="${val}" ${r.account_type === val ? "selected" : ""}>${escapeHtml(
                  lbl
                )}</option>`
            )
            .join("");
          const ownerOpts = buildOwnerOptionsHtml(r.account_type, r.owner);

          return `
            <tr class="${r.is_closed ? "closed-acct-row" : ""}">
              <td>
                <input
                  type="checkbox"
                  data-md-select="${escapeHtml(r.md_id)}"
                  ${r.selected ? "checked" : ""}
                  aria-label="Import ${escapeHtml(r.name)}"
                >
              </td>
              <th scope="row">
                <div>${escapeHtml(r.name)} ${badgesHtml}</div>
                ${r.institution ? `<div class="field-hint">${escapeHtml(r.institution)}</div>` : ""}
              </th>
              <td>
                <select
                  class="acct-type-select"
                  data-md-type="${escapeHtml(r.md_id)}"
                  aria-label="Account type for ${escapeHtml(r.name)}"
                >${typeOpts}</select>
              </td>
              <td>
                <select
                  class="acct-owner-select"
                  data-md-owner="${escapeHtml(r.md_id)}"
                  aria-label="Account owner for ${escapeHtml(r.name)}"
                >${ownerOpts}</select>
              </td>
              <td>
                <input
                  type="checkbox"
                  data-md-closed="${escapeHtml(r.md_id)}"
                  ${r.is_closed ? "checked" : ""}
                  aria-label="Mark ${escapeHtml(r.name)} as closed"
                >
              </td>
              <td class="num-col">${fmtCurrency(r.cash_balance)}</td>
              <td class="num-col">${r.security_count > 0 ? r.security_count : "—"}</td>
              <td class="num-col">${r.tx_count}</td>
            </tr>`;
        })
        .join("");

      updateSelectedCountAndButtons();
    }

    WC.modals.openArchivePreviewDialog = function (rawPayload, previewData, importOptions = {}) {
      const rawMode = String(importOptions?.import_mode || "").trim();
      const modeVal =
        rawMode === "new_file" || rawMode === "merge" || rawMode === "replace_accounts"
          ? rawMode
          : "replace_accounts";
      const resolvedNewName =
        String(importOptions?.new_datafile_name || "").trim() || "Imported Household";
      const preserveRules =
        importOptions?.preserve_category_rules !== undefined
          ? Boolean(importOptions.preserve_category_rules)
          : true;
      LAST_ARCHIVE_PREVIEW_DATA = previewData || null;
      S.PENDING_MD_IMPORT_RAW_PAYLOAD = rawPayload;
      S.PENDING_MD_IMPORT_OPTIONS = {
        import_mode: modeVal,
        new_datafile_name: resolvedNewName,
        preserve_category_rules: modeVal === "replace_accounts" && preserveRules,
      };
      if (modeSelect) modeSelect.value = modeVal;
      if (newNameInput) newNameInput.value = resolvedNewName;
      S.MD_PREVIEW_SEARCH_QUERY = "";
      if (searchInp) searchInp.value = "";
      if (errEl) {
        errEl.hidden = true;
        errEl.textContent = "";
      }

      S.PENDING_MD_PREVIEW_ROWS = (previewData.accounts || []).map((a) => {
        const initType = String(a.inferred_type || "checking").toLowerCase();
        const rawOwner = String(a.default_owner || "person_1").toLowerCase();
        return {
          ...a,
          selected: Boolean(a.default_selected),
          account_type: initType,
          owner:
            INDIVIDUAL_ONLY_ACCOUNT_TYPES.has(initType) && rawOwner === "joint"
              ? "person_1"
              : rawOwner,
          is_closed: Boolean(a.default_is_closed),
        };
      });

      syncArchiveDestinationUi();
      renderMdPreviewTable();
      if (!dialog.open) {
        dialog.showModal();
      }
    };

    modeSelect?.addEventListener("change", () => {
      syncArchiveDestinationUi();
    });
    newNameInput?.addEventListener("input", () => {
      syncArchiveDestinationUi();
    });

    searchInp?.addEventListener("input", () => {
      S.MD_PREVIEW_SEARCH_QUERY = searchInp.value || "";
      renderMdPreviewTable();
    });

    btnSelectAll?.addEventListener("click", () => {
      S.PENDING_MD_PREVIEW_ROWS.forEach((r) => {
        r.selected = true;
      });
      renderMdPreviewTable();
    });

    btnSelectActive?.addEventListener("click", () => {
      S.PENDING_MD_PREVIEW_ROWS.forEach((r) => {
        r.selected = Boolean(r.is_active_visible);
      });
      renderMdPreviewTable();
    });

    btnSelectNone?.addEventListener("click", () => {
      S.PENDING_MD_PREVIEW_ROWS.forEach((r) => {
        r.selected = false;
      });
      renderMdPreviewTable();
    });

    tbody?.addEventListener("change", (e) => {
      const selId = e.target.getAttribute("data-md-select");
      if (selId !== null) {
        const row = S.PENDING_MD_PREVIEW_ROWS.find((r) => String(r.md_id) === String(selId));
        if (row) row.selected = Boolean(e.target.checked);
        updateSelectedCountAndButtons();
        return;
      }

      const typeId = e.target.getAttribute("data-md-type");
      if (typeId !== null) {
        const row = S.PENDING_MD_PREVIEW_ROWS.find((r) => String(r.md_id) === String(typeId));
        if (row) {
          row.account_type = e.target.value;
          if (INDIVIDUAL_ONLY_ACCOUNT_TYPES.has(row.account_type) && row.owner === "joint") {
            row.owner = "person_1";
          }
          renderMdPreviewTable();
        }
        return;
      }

      const ownerId = e.target.getAttribute("data-md-owner");
      if (ownerId !== null) {
        const row = S.PENDING_MD_PREVIEW_ROWS.find((r) => String(r.md_id) === String(ownerId));
        if (row) row.owner = e.target.value;
        return;
      }

      const closedId = e.target.getAttribute("data-md-closed");
      if (closedId !== null) {
        const row = S.PENDING_MD_PREVIEW_ROWS.find((r) => String(r.md_id) === String(closedId));
        if (row) {
          row.is_closed = Boolean(e.target.checked);
          renderMdPreviewTable();
        }
      }
    });

    document.getElementById("btn-close-md-preview")?.addEventListener("click", () => dialog.close());
    document.getElementById("btn-cancel-md-import")?.addEventListener("click", () => dialog.close());

    btnConfirm?.addEventListener("click", async () => {
      const selectedRows = S.PENDING_MD_PREVIEW_ROWS.filter((r) => r.selected);
      if (!S.PENDING_MD_IMPORT_RAW_PAYLOAD || selectedRows.length === 0) return;

      const selectedIds = selectedRows.map((r) => String(r.md_id));
      const overrides = {};
      selectedRows.forEach((r) => {
        overrides[String(r.md_id)] = {
          account_type: r.account_type,
          owner: r.owner,
          is_closed: Boolean(r.is_closed),
        };
      });

      syncArchiveDestinationUi();
      const anyClosedSelected = selectedRows.some((r) => Boolean(r.is_closed));
      dialog.close();

      try {
        await withGlobalBusy(
          `Importing ${selectedIds.length} selected account${selectedIds.length === 1 ? "" : "s"}…`,
          async () => {
            const mode = String(S.PENDING_MD_IMPORT_OPTIONS?.import_mode || "replace_accounts");
            const newDfName = String(S.PENDING_MD_IMPORT_OPTIONS?.new_datafile_name || "").trim();
            const preserveCategoryRules =
              mode === "replace_accounts" &&
              (S.PENDING_MD_IMPORT_OPTIONS?.preserve_category_rules !== undefined
                ? Boolean(S.PENDING_MD_IMPORT_OPTIONS.preserve_category_rules)
                : true);
            const isFilePayload =
              (typeof File !== "undefined" && S.PENDING_MD_IMPORT_RAW_PAYLOAD instanceof File) ||
              (typeof Blob !== "undefined" && S.PENDING_MD_IMPORT_RAW_PAYLOAD instanceof Blob);
            let importReqOptions;
            if (isFilePayload) {
              const fd = new FormData();
              const fname =
                (S.PENDING_MD_IMPORT_RAW_PAYLOAD && S.PENDING_MD_IMPORT_RAW_PAYLOAD.name) ||
                "archive_import.dat";
              fd.append("file", S.PENDING_MD_IMPORT_RAW_PAYLOAD, fname);
              fd.append("selected_account_ids_json", JSON.stringify(selectedIds));
              fd.append("account_overrides_json", JSON.stringify(overrides));
              fd.append("import_mode", mode);
              if (newDfName) {
                fd.append("new_datafile_name", newDfName);
              }
              fd.append(
                "preserve_category_rules",
                preserveCategoryRules ? "true" : "false"
              );
              importReqOptions = { method: "POST", body: fd };
            } else {
              const isRawTextPayload =
                S.PENDING_MD_IMPORT_RAW_PAYLOAD &&
                typeof S.PENDING_MD_IMPORT_RAW_PAYLOAD === "object" &&
                typeof S.PENDING_MD_IMPORT_RAW_PAYLOAD.raw_text === "string";
              const importBody = isRawTextPayload
                ? {
                    raw_text: S.PENDING_MD_IMPORT_RAW_PAYLOAD.raw_text,
                    selected_account_ids: selectedIds,
                    account_overrides: overrides,
                    import_mode: mode,
                    new_datafile_name: newDfName || undefined,
                    preserve_category_rules: preserveCategoryRules,
                  }
                : {
                    payload: S.PENDING_MD_IMPORT_RAW_PAYLOAD,
                    selected_account_ids: selectedIds,
                    account_overrides: overrides,
                    import_mode: mode,
                    new_datafile_name: newDfName || undefined,
                    preserve_category_rules: preserveCategoryRules,
                  };
              importReqOptions = {
                method: "POST",
                body: JSON.stringify(importBody),
              };
            }
            const res = await WC.api.request("/api/backup/import", importReqOptions);
            S.PENDING_MD_IMPORT_RAW_PAYLOAD = null;
            S.PENDING_MD_IMPORT_OPTIONS = {
              import_mode: "replace",
              new_datafile_name: "",
              preserve_category_rules: false,
            };
            S.SELECTED_REGISTER_ACCOUNT_ID = "all";
            S.REGISTER_QUERY_RESULT = null;
            if (anyClosedSelected) {
              S.SHOW_CLOSED_ACCOUNTS = true;
            }
            WC.getTab("projections")?.resetOverrides?.();
            WC.state.whatIfResult = null;
            WC.state.projectionsPreviewPayload = null;
            await WC.api.refreshDashboard({ resetDirtyForms: true });
            const rc = (res && res.row_counts) || {};
            const skippedCnt = Number(rc.skipped_duplicates || 0);
            const skippedNote =
              skippedCnt > 0
                ? ` (${skippedCnt.toLocaleString("en-US")} duplicate ${
                    skippedCnt === 1 ? "entry" : "entries"
                  } skipped)`
                : "";
            const createdDf = res?.datafile?.display_name;
            const dfNote = createdDf ? ` into "${createdDf}"` : "";
            showNotice(
              `Imported ${Number(rc.accounts ?? 0)} accounts and ${Number(
                rc.transactions ?? 0
              ).toLocaleString("en-US")} register entries${dfNote}${skippedNote}.`,
              false
            );
          }
        );
      } catch (err) {
        if (err && err.payload && err.payload.diagnostic_report) {
          dialog.close();
          openAppDialog("program-migration-dialog");
          const migForm = document.getElementById("program-migration-form");
          if (migForm) {
            showFormError(migForm, `Archive import failed: ${err.message}`);
            WC.ui.populateImportDiagnosticAccordion(
              migForm,
              err.payload.diagnostic_report,
              err.payload.support_email
            );
          }
        } else {
          showNotice(`Archive import failed: ${err.message}`, true);
        }
      }
    });
  }

  function setupProgramMigrationDialog() {
    const dialog = document.getElementById("program-migration-dialog");
    const form = document.getElementById("program-migration-form");
    if (!dialog || !form || dialog.__wcBound) return;
    dialog.__wcBound = true;

    const guideBox = document.getElementById("program-migration-guide-box");
    const fileInp = document.getElementById("program-migration-file");
    const modeSel = document.getElementById("program-migration-mode");
    const newNameWrap = document.getElementById("program-migration-new-name-wrap");
    const newNameInp = document.getElementById("program-migration-new-name");
    const preserveWrap = document.getElementById("program-migration-preserve-rules-wrap");
    const preserveChk = document.getElementById("program-migration-preserve-rules");

    const PROGRAM_GUIDES = {
      quicken_mac: {
        title: "Exporting all accounts from Quicken Classic for Mac:",
        steps: [
          "In Quicken Mac, select <strong>All Transactions</strong> (or <strong>All Accounts</strong>) in the left sidebar and set the date filter to <strong>All Dates</strong>.",
          "Choose <strong>File → Export → Register Transactions to CSV File…</strong> (single-account <code>.QFX</code> downloads are bank statements rather than full Quicken exports, and legacy <code>.QIF</code> is excluded).",
          "Select the exported <code>.csv</code> file below to preview accounts, pair <code>[Account]</code> transfers, and keep your <code>Parent: Subcategory</code> categories.",
        ],
      },
      quicken_win: {
        title: "Exporting all accounts from Quicken Classic for Windows:",
        steps: [
          "Open <strong>Reports → Banking → Transaction</strong>, set Date Range to <strong>Include all dates</strong>, and include <strong>All Accounts</strong>.",
          "Click the <strong>Export</strong> icon in the report toolbar and choose <strong>Export to Excel Compatible Format (.txt / .tsv)</strong> or <strong>CSV</strong>.",
          "Select that exported <code>.txt</code>, <code>.tsv</code>, or <code>.csv</code> file below to preview accounts, link transfers, and preserve your categories.",
        ],
      },
      moneydance: {
        title: "Exporting a full archive from Moneydance:",
        steps: [
          "In Moneydance, choose <strong>File → Export Backup…</strong> or export as a <strong>Moneydance JSON (<code>.json</code>)</strong> archive.",
          "If Moneydance saves a compressed <code>.moneydancearchive</code> zip, extract the inner <code>root.mdinternal</code> / <code>.json</code> file locally.",
          "Select the <code>.json</code> file below—investment share lots, splits, transfers, and hierarchical <code>Parent: Subcategory</code> categories import directly.",
        ],
      },
      other_csv: {
        title: "Exporting from Monarch Money, YNAB, Empower, or Multi-Account CSV:",
        steps: [
          "Export your full transaction history as a single <code>.csv</code> or <code>.tsv</code> file that includes <strong>Date</strong>, <strong>Account</strong>, <strong>Payee / Merchant</strong>, <strong>Category</strong>, and <strong>Amount</strong> columns.",
          "Select the exported file below to inspect detected accounts, verify Checking / Brokerage / IRA / Roth types, and choose whether to create a new data file or merge.",
          "Have a single-account bank or brokerage statement instead? Use <strong>Import bank / brokerage statement</strong> on the Accounts tab.",
        ],
      },
    };

    function renderGuide(guideKey) {
      const spec = PROGRAM_GUIDES[guideKey] || PROGRAM_GUIDES.quicken_mac;
      dialog.querySelectorAll("[data-program-guide]").forEach((btn) => {
        const isAct = btn.getAttribute("data-program-guide") === guideKey;
        btn.classList.toggle("active", isAct);
        btn.classList.toggle("is-active", isAct);
        btn.setAttribute("aria-pressed", isAct ? "true" : "false");
      });
      if (guideBox) {
        guideBox.innerHTML = `
          <strong>${spec.title}</strong>
          <ol>${spec.steps.map((st) => `<li>${st}</li>`).join("")}</ol>
        `;
      }
    }

    const modeHintEl = document.getElementById("program-migration-mode-hint");
    function syncModeVisibility() {
      const mode = String(modeSel?.value || "new_file");
      if (newNameWrap) {
        newNameWrap.hidden = mode !== "new_file";
      }
      if (newNameInp) {
        newNameInp.required = mode === "new_file";
      }
      if (preserveWrap) {
        preserveWrap.hidden = mode !== "replace_accounts";
      }
      if (mode !== "replace_accounts" && preserveChk) {
        preserveChk.checked = false;
      }
      if (modeHintEl) {
        modeHintEl.textContent =
          mode === "merge"
            ? "Adds imported accounts and entries into your active file while skipping duplicate entries."
            : mode === "replace_accounts"
              ? "Replaces accounts and entries in your active file while keeping your profile, portfolio strategies, and planned Big Purchases."
              : "Creates an isolated data file in the top App Bar without modifying your active file.";
      }
    }

    dialog.addEventListener("click", (e) => {
      const guideBtn = e.target.closest("[data-program-guide]");
      if (guideBtn) {
        renderGuide(guideBtn.getAttribute("data-program-guide") || "quicken_mac");
      }
    });

    modeSel?.addEventListener("change", syncModeVisibility);

    fileInp?.addEventListener("change", () => {
      form.querySelectorAll("[data-dialog-error]").forEach((b) => {
        b.hidden = true;
        b.textContent = "";
      });
      WC.ui.clearImportDiagnosticAccordion(dialog);
      const f = fileInp.files && fileInp.files[0];
      if (!f || !newNameInp) return;
      const curVal = String(newNameInp.value || "").trim();
      if (!curVal || curVal === "Imported Household") {
        const stem = String(f.name || "")
          .replace(/\.[^.]+$/, "")
          .replace(/[_-]+/g, " ")
          .trim();
        if (stem) {
          newNameInp.value = stem.slice(0, 80);
        }
      }
    });

    WC.registerDialogHook("program-migration-dialog", {
      afterOverrides() {
        if (preserveChk) {
          preserveChk.checked = false;
        }
        syncModeVisibility();
        WC.ui.clearImportDiagnosticAccordion(dialog);
      },
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (WC.state.busyDepth > 0) return;
      const f = fileInp && fileInp.files && fileInp.files[0];
      if (!f) {
        showFormError(form, "Choose an exported .csv, .tsv, .txt, or .json file first.");
        return;
      }
      const mode = String(modeSel?.value || "new_file");
      const preserveCategoryRules =
        mode === "replace_accounts" && Boolean(preserveChk && preserveChk.checked);
      const newDfName =
        String(newNameInp?.value || "").trim() || "Imported Household";
      try {
        await withGlobalBusy("Inspecting exported file…", async () => {
          const previewFd = new FormData();
          previewFd.append("file", f, f.name || "export.csv");
          const preview = await WC.api.request("/api/backup/preview-import", {
            method: "POST",
            body: previewFd,
          });
          dialog.close();
          fileInp.value = "";
          if (
            preview &&
            (preview.requires_account_selection ||
              (Array.isArray(preview.accounts) && preview.accounts.length > 0)) &&
            typeof WC.modals?.openArchivePreviewDialog === "function"
          ) {
            WC.modals?.openArchivePreviewDialog(f, preview, {
              import_mode: mode,
              new_datafile_name: newDfName,
              preserve_category_rules: preserveCategoryRules,
            });
          } else {
            const impFd = new FormData();
            impFd.append("file", f, f.name || "export.json");
            impFd.append("import_mode", mode);
            if (newDfName) {
              impFd.append("new_datafile_name", newDfName);
            }
            impFd.append(
              "preserve_category_rules",
              preserveCategoryRules ? "true" : "false"
            );
            const res = await WC.api.request("/api/backup/import", {
              method: "POST",
              body: impFd,
            });
            S.SELECTED_REGISTER_ACCOUNT_ID = "all";
            S.REGISTER_QUERY_RESULT = null;
            WC.getTab("projections")?.resetOverrides?.();
            WC.state.whatIfResult = null;
            WC.state.projectionsPreviewPayload = null;
            await WC.api.refreshDashboard({ resetDirtyForms: true });
            const rc = (res && res.row_counts) || {};
            showNotice(
              `Imported ${Number(rc.accounts ?? 0)} accounts and ${Number(
                rc.transactions ?? 0
              ).toLocaleString("en-US")} register entries.`,
              false
            );
          }
        });
      } catch (err) {
        showFormError(form, (err && (err.userMessage || err.message)) || String(err));
        if (err && err.payload && err.payload.diagnostic_report) {
          WC.ui.populateImportDiagnosticAccordion(
            form,
            err.payload.diagnostic_report,
            err.payload.support_email
          );
        }
      }
    });
  }

  function setupCsvMapperDialog() {
    const dialog = document.getElementById("csv-mapper-dialog");
    if (!dialog || dialog.__wcBound) return;
    dialog.__wcBound = true;

    const acctSelect = document.getElementById("csv-mapper-account");
    const fileInput = document.getElementById("csv-mapper-file");
    const fileWrap = document.getElementById("csv-source-file-wrap");
    const pasteWrap = document.getElementById("csv-source-paste-wrap");
    const pasteTextarea = document.getElementById("csv-paste-textarea");
    const btnParsePaste = document.getElementById("btn-csv-parse-paste");
    const colsSection = document.getElementById("csv-mapper-columns-section");
    const summaryBadge = document.getElementById("csv-mapper-summary-badge");
    const warningsBox = document.getElementById("csv-mapper-warnings-box");
    const errorsBox = document.getElementById("csv-mapper-errors-box");
    const errorsList = document.getElementById("csv-mapper-errors-list");
    const previewWrap = document.getElementById("csv-mapper-preview-wrapper");
    const previewTbody = document.getElementById("csv-mapper-preview-tbody");
    const promptTextarea = document.getElementById("zero-pii-prompt-textarea");
    const btnConfirm = document.getElementById("btn-confirm-csv-import");

    if (promptTextarea) {
      promptTextarea.value = getCanonicalZeroPiiPrompt();
    }

    function populateMapperAccounts(selectedAccountId) {
      WC.ui.applyDialogAccountSelect(acctSelect, "csv-mapper-account", {
        selectedAccountId,
      });
    }

    function readExplicitMappingFromSelects() {
      const mapping = {};
      dialog.querySelectorAll("select[data-map-key]").forEach((sel) => {
        const key = sel.getAttribute("data-map-key");
        if (key) {
          mapping[key] = sel.value || "";
        }
      });
      const invertChk = document.getElementById("csv-invert-sign-checkbox");
      mapping.invert_sign =
        Boolean(invertChk && !invertChk.disabled && invertChk.checked) ? "true" : "false";
      return mapping;
    }

    function syncCsvInvertSignState() {
      const invertChk = document.getElementById("csv-invert-sign-checkbox");
      if (!invertChk) return;
      const debitCol = String(
        dialog.querySelector('select[data-map-key="debit_col"]')?.value || ""
      ).trim();
      const creditCol = String(
        dialog.querySelector('select[data-map-key="credit_col"]')?.value || ""
      ).trim();
      const hasSplitDebitCredit = Boolean(debitCol && creditCol);
      if (hasSplitDebitCredit) {
        invertChk.checked = false;
      }
      invertChk.disabled = hasSplitDebitCredit;
    }

    function populateColumnSelects(headers, resolvedMapping) {
      colsSection.hidden = !headers || headers.length === 0;
      dialog.querySelectorAll("select[data-map-key]").forEach((sel) => {
        const key = sel.getAttribute("data-map-key");
        const chosen = (resolvedMapping && resolvedMapping[key]) || "";
        const opts = ['<option value="">-- Not mapped --</option>'].concat(
          (headers || []).map(
            (h) =>
              `<option value="${escapeHtml(h)}" ${
                h === chosen ? "selected" : ""
              }>${escapeHtml(h)}</option>`
          )
        );
        sel.innerHTML = opts.join("");
      });
      const invertChk = document.getElementById("csv-invert-sign-checkbox");
      if (invertChk && resolvedMapping) {
        invertChk.checked =
          String(resolvedMapping.invert_sign || "false").toLowerCase() === "true";
      }
      syncCsvInvertSignState();
    }

    function renderPreviewOutcome(previewPayload) {
      if (previewPayload.zero_pii_ai_prompt && promptTextarea) {
        promptTextarea.value = previewPayload.zero_pii_ai_prompt;
      }
      if (Array.isArray(previewPayload.headers)) {
        populateColumnSelects(previewPayload.headers, previewPayload.resolved_mapping);
      }

      const delimLabel = previewPayload.detected_delimiter === "tab" ? "Tab (TSV)" : "Comma (CSV)";
      const newAccts = previewPayload.accounts_to_create || [];
      const newAcctsNote =
        newAccts.length > 0
          ? ` · <span><strong>New accounts:</strong> ${escapeHtml(newAccts.join(", "))}</span>`
          : "";

      summaryBadge.hidden = false;
      summaryBadge.innerHTML = `
        <span><strong>Delimiter:</strong> ${delimLabel}</span> ·
        <span><strong>Columns found:</strong> ${(previewPayload.headers || []).length}</span> ·
        <span><strong>Valid rows:</strong> ${previewPayload.valid_row_count || 0} / ${previewPayload.total_data_rows || 0}</span> ·
        <span><strong>Errors:</strong> ${previewPayload.error_count || 0}</span>${newAcctsNote}
      `;

      const warnings = previewPayload.warnings || [];
      if (warningsBox) {
        if (warnings.length > 0) {
          warningsBox.hidden = false;
          warningsBox.innerHTML = warnings.map((w) => `<div>${escapeHtml(w)}</div>`).join("");
        } else {
          warningsBox.hidden = true;
          warningsBox.innerHTML = "";
        }
      }

      const lineErrors = previewPayload.line_errors || [];
      if (lineErrors.length > 0) {
        errorsBox.hidden = false;
        errorsList.innerHTML = lineErrors
          .map((err) => `<li>${escapeHtml(err.message || JSON.stringify(err))}</li>`)
          .join("");
      } else {
        errorsBox.hidden = true;
        errorsList.innerHTML = "";
      }

      const rows = previewPayload.preview_rows || [];
      if (rows.length > 0) {
        previewWrap.hidden = false;
        previewTbody.innerHTML = rows
          .map((r) => {
            const secLabel = r.ticker
              ? ` · <strong>${escapeHtml(r.ticker)}</strong> (${fmtShares(r.shares_delta)} sh)`
              : "";
            const acctCell = r.account_name
              ? `${escapeHtml(r.account_name)}${
                  r.will_create_account ? ' <span class="freshness-badge">New</span>' : ""
                }`
              : "Selected account";
            return `
            <tr>
              <td class="num-col">${r.line_number}</td>
              <th scope="row" class="register-date-cell">${escapeHtml(r.posted_date)}</th>
              <td>${acctCell}</td>
              <td>${escapeHtml(txTypeLabel(r.tx_type))}</td>
              <td>${escapeHtml(r.payee)}${secLabel}</td>
              <td>${escapeHtml(txCategoryLabel(r.category))}</td>
              <td class="num-col ${r.amount >= 0 ? "text-green" : "text-red"}">${fmtSignedCurrency(r.amount)}</td>
              <td>${escapeHtml(r.memo || "")}</td>
            </tr>`;
          })
          .join("");
      } else {
        previewWrap.hidden = true;
        previewTbody.innerHTML = "";
      }

      if (!previewPayload.valid && previewPayload.diagnostic_report) {
        WC.ui.populateImportDiagnosticAccordion(
          dialog,
          previewPayload.diagnostic_report,
          previewPayload.support_email
        );
      } else {
        WC.ui.clearImportDiagnosticAccordion(dialog);
      }

      btnConfirm.disabled = !previewPayload.valid;
    }

    async function runCsvPreview(useSelectOverrides = false) {
      if (!S.ACTIVE_CSV_MAPPER_FILE && !S.ACTIVE_CSV_MAPPER_TEXT.trim()) return;
      try {
        const explicitMapping = useSelectOverrides ? readExplicitMappingFromSelects() : null;
        let reqOpts;
        if (S.ACTIVE_CSV_MAPPER_FILE) {
          const fd = new FormData();
          fd.append("account_id", String(Number(acctSelect.value)));
          fd.append(
            "file",
            S.ACTIVE_CSV_MAPPER_FILE,
            S.ACTIVE_CSV_MAPPER_FILENAME || S.ACTIVE_CSV_MAPPER_FILE.name || "statement.csv"
          );
          if (explicitMapping && Object.keys(explicitMapping).length > 0) {
            fd.append("column_mapping_json", JSON.stringify(explicitMapping));
          }
          reqOpts = { method: "POST", body: fd };
        } else {
          reqOpts = {
            method: "POST",
            body: JSON.stringify({
              account_id: Number(acctSelect.value),
              csv_text: S.ACTIVE_CSV_MAPPER_TEXT,
              column_mapping: explicitMapping,
            }),
          };
        }
        const preview = await WC.api.request("/api/transactions/preview-csv", reqOpts);
        renderPreviewOutcome(preview);
      } catch (err) {
        const p = err.payload || {};
        renderPreviewOutcome({
          headers: [],
          resolved_mapping: {},
          total_data_rows: 0,
          valid_row_count: 0,
          valid: false,
          error_count: (p.line_errors || []).length || 1,
          line_errors: p.line_errors || [{ message: err.message }],
          warnings: p.warnings || [],
          preview_rows: [],
          zero_pii_ai_prompt: p.zero_pii_ai_prompt || getCanonicalZeroPiiPrompt(),
          diagnostic_report: p.diagnostic_report || "",
          support_email: p.support_email || "support@ebenezermoney.com",
        });
      }
    }

    function setCsvSourceMode(mode) {
      const isPaste = mode === "paste";
      dialog.querySelectorAll("[data-csv-source-mode]").forEach((btn) => {
        const active = (btn.getAttribute("data-csv-source-mode") === "paste") === isPaste;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      });
      if (fileWrap) fileWrap.hidden = isPaste;
      if (pasteWrap) pasteWrap.hidden = !isPaste;
    }

    WC.modals.openEbenezerCsvMapper = async function ({
      accountId,
      csvText = "",
      fileObj = null,
      filename = "statement.csv",
      initialErrorPayload = null,
      initialMode = "file",
    }) {
      const usePaste = initialMode === "paste";
      setCsvSourceMode(usePaste ? "paste" : "file");
      populateMapperAccounts(accountId);
      S.ACTIVE_CSV_MAPPER_FILE = !usePaste && fileObj ? fileObj : null;
      S.ACTIVE_CSV_MAPPER_TEXT = !S.ACTIVE_CSV_MAPPER_FILE && csvText ? csvText : "";
      S.ACTIVE_CSV_MAPPER_FILENAME =
        (S.ACTIVE_CSV_MAPPER_FILE && S.ACTIVE_CSV_MAPPER_FILE.name) ||
        filename ||
        (usePaste ? "pasted_transactions.csv" : "statement.csv");
      if (fileInput) fileInput.value = "";
      if (pasteTextarea) pasteTextarea.value = usePaste ? S.ACTIVE_CSV_MAPPER_TEXT : "";
      colsSection.hidden = true;
      summaryBadge.hidden = true;
      if (warningsBox) warningsBox.hidden = true;
      errorsBox.hidden = true;
      previewWrap.hidden = true;
      btnConfirm.disabled = true;
      WC.ui.clearImportDiagnosticAccordion(dialog);
      dialog.showModal();
      if (usePaste && !S.ACTIVE_CSV_MAPPER_TEXT.trim() && pasteTextarea && typeof pasteTextarea.focus === "function") {
        pasteTextarea.focus();
      }

      if (S.ACTIVE_CSV_MAPPER_FILE || S.ACTIVE_CSV_MAPPER_TEXT.trim()) {
        await runCsvPreview(false);
      } else if (initialErrorPayload) {
        renderPreviewOutcome({
          headers: [],
          resolved_mapping: {},
          total_data_rows: 0,
          valid_row_count: 0,
          valid: false,
          error_count: (initialErrorPayload.line_errors || []).length || 1,
          line_errors: initialErrorPayload.line_errors || [],
          warnings: initialErrorPayload.warnings || [],
          preview_rows: [],
          zero_pii_ai_prompt: initialErrorPayload.zero_pii_ai_prompt || getCanonicalZeroPiiPrompt(),
          diagnostic_report: initialErrorPayload.diagnostic_report || "",
          support_email: initialErrorPayload.support_email || "support@ebenezermoney.com",
        });
      }
    };

    dialog.querySelectorAll("[data-csv-source-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.getAttribute("data-csv-source-mode") === "paste" ? "paste" : "file";
        setCsvSourceMode(nextMode);
        if (nextMode === "paste" && pasteTextarea && typeof pasteTextarea.focus === "function") {
          pasteTextarea.focus();
        }
      });
    });

    btnParsePaste?.addEventListener(
      "click",
      runUiAsync(async () => {
        const pasted = String(pasteTextarea?.value || "");
        if (!pasted.trim()) {
          errorsBox.hidden = false;
          errorsList.innerHTML =
            "<li>Paste at least a header row and one transaction row from your spreadsheet or CSV file.</li>";
          btnConfirm.disabled = true;
          return;
        }
        S.ACTIVE_CSV_MAPPER_FILE = null;
        S.ACTIVE_CSV_MAPPER_FILENAME = pasted.includes("\t")
          ? "pasted_transactions.tsv"
          : "pasted_transactions.csv";
        S.ACTIVE_CSV_MAPPER_TEXT = pasted;
        await runCsvPreview(false);
      })
    );

    fileInput?.addEventListener("change", async () => {
      const f = fileInput.files && fileInput.files[0];
      if (!f) return;
      S.ACTIVE_CSV_MAPPER_FILE = f;
      S.ACTIVE_CSV_MAPPER_TEXT = "";
      S.ACTIVE_CSV_MAPPER_FILENAME = f.name || "statement.csv";
      await runCsvPreview(false);
    });

    acctSelect?.addEventListener("change", () => runCsvPreview(false));
    dialog.querySelectorAll("select[data-map-key]").forEach((sel) => {
      sel.addEventListener("change", () => {
        syncCsvInvertSignState();
        return runCsvPreview(true);
      });
    });
    document
      .getElementById("csv-invert-sign-checkbox")
      ?.addEventListener("change", () => runCsvPreview(true));

    document.getElementById("btn-close-csv-mapper")?.addEventListener("click", () => dialog.close());
    document.getElementById("btn-cancel-csv-mapper")?.addEventListener("click", () => dialog.close());

    document.getElementById("btn-copy-ai-prompt")?.addEventListener("click", async () => {
      if (!promptTextarea) return;
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(promptTextarea.value);
        showNotice("Copied privacy-safe converter prompt to clipboard.", false);
      } else {
        if (typeof promptTextarea.select === "function") {
          promptTextarea.select();
        }
        showNotice("Selected converter prompt text.", false);
      }
    });

    btnConfirm?.addEventListener("click", async () => {
      if (!S.ACTIVE_CSV_MAPPER_FILE && !S.ACTIVE_CSV_MAPPER_TEXT.trim()) return;
      btnConfirm.disabled = true;
      try {
        await withGlobalBusy("Importing CSV rows…", async () => {
          const targetAcctId = Number(acctSelect.value);
          const saveChk = document.getElementById("csv-save-mapping-checkbox");
          const importRes = await WC.api.importFile({
            accountId: targetAcctId,
            filename: S.ACTIVE_CSV_MAPPER_FILENAME,
            fileObj: S.ACTIVE_CSV_MAPPER_FILE,
            rawText: S.ACTIVE_CSV_MAPPER_FILE ? undefined : S.ACTIVE_CSV_MAPPER_TEXT,
            columnMapping: readExplicitMappingFromSelects(),
            saveMapping: Boolean(saveChk && saveChk.checked && targetAcctId > 0),
          });
          const targetIds = importRes.target_account_ids || [];
          if (targetAcctId === 0 || targetIds.length > 1) {
            S.SELECTED_REGISTER_ACCOUNT_ID = "all";
            S.ACTIVE_TARGET_ACCOUNT_ID = Number(importRes.account_id || 0) || null;
          } else {
            S.SELECTED_REGISTER_ACCOUNT_ID = String(targetAcctId);
            S.ACTIVE_TARGET_ACCOUNT_ID = targetAcctId;
          }
          S.SELECTED_REGISTER_CATEGORY = "all";
          S.SELECTED_EXACT_CATEGORY_KEY = "";
          S.REGISTER_SEARCH_QUERY = "";
          S.REGISTER_QUERY_RESULT = null;
          dialog.close();
          await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
          if (WC.state.activeTab === "accounts") {
            await A.fetchFilteredRegisterTransactions();
          }
          const createdCount = (importRes.accounts_created || []).length;
          const createdSuffix =
            createdCount > 0 ? ` · ${createdCount} account${createdCount === 1 ? "" : "s"} created` : "";
          const xferSuffix = formatMatchedTransfersSuffix(importRes);
          const warnSuffix =
            importRes.warnings && importRes.warnings.length > 0
              ? ` Note: ${importRes.warnings[0]}`
              : "";
          showNotice(
            `CSV import complete: ${importRes.imported_count} imported, ${importRes.deduplicated_count} duplicates skipped${createdSuffix}${xferSuffix}.${warnSuffix}`,
            false
          );
        });
      } catch (err) {
        if (err.payload && (err.payload.line_errors || err.payload.diagnostic_report)) {
          renderPreviewOutcome({
            headers: [],
            resolved_mapping: readExplicitMappingFromSelects(),
            total_data_rows: 0,
            valid_row_count: 0,
            valid: false,
            error_count: (err.payload.line_errors || []).length || 1,
            line_errors: err.payload.line_errors || [{ message: err.message }],
            warnings: err.payload.warnings || [],
            preview_rows: [],
            zero_pii_ai_prompt: err.payload.zero_pii_ai_prompt || getCanonicalZeroPiiPrompt(),
            diagnostic_report: err.payload.diagnostic_report || "",
            support_email: err.payload.support_email || "support@ebenezermoney.com",
          });
        } else {
          showNotice(`CSV import failed: ${err.message}`, true);
        }
      }
    });
  }

  function resetSimplefinPreviewUi() {
    const prevWrap = document.getElementById("simplefin-preview-container");
    const singleWrap = document.getElementById("simplefin-single-account-wrap");
    if (prevWrap) {
      prevWrap.innerHTML = "";
      prevWrap.hidden = true;
    }
    if (singleWrap) {
      singleWrap.hidden = false;
    }
  }

  function syncSimplefinSavedCredentialsBanner() {
    const banner = document.getElementById("simplefin-saved-banner");
    if (!banner) return;
    const hasCreds = Boolean(WC.state.payload?.user_profile?.has_simplefin_credentials);
    banner.hidden = !hasCreds;
  }

  function renderSimplefinPreviewAccounts(discoveredAccounts, warnings = []) {
    const prevWrap = document.getElementById("simplefin-preview-container");
    const singleWrap = document.getElementById("simplefin-single-account-wrap");
    if (!prevWrap) return;
    const list = Array.isArray(discoveredAccounts) ? discoveredAccounts : [];
    const warnList = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
    const warnHtml =
      warnList.length > 0
        ? `<div id="simplefin-preview-warnings" class="sample-basis-badge" role="status" style="margin-bottom:0.5rem;"><strong>SimpleFIN notice:</strong> ${warnList.map((w) => escapeHtml(w)).join(" · ")}</div>`
        : "";
    if (list.length === 0) {
      prevWrap.innerHTML = `${warnHtml}<p class="field-hint">No SimpleFIN accounts were returned by this feed.</p>`;
      prevWrap.hidden = false;
      if (singleWrap) singleWrap.hidden = false;
      return;
    }
    const fallbackAcctId = Number(document.getElementById("simplefin-account")?.value || 0);
    const rowsHtml = list
      .map((acc) => {
        const sfinId = String(acc.sfin_id || "");
        const matchedId = Number(acc.matched_account_id || 0);
        const fallbackId = matchedId <= 0 && list.length === 1 && fallbackAcctId > 0 ? fallbackAcctId : 0;
        const orgPrefix = acc.org_name ? `${acc.org_name} · ` : "";
        const dispLabel = `${orgPrefix}${acc.name || sfinId}`;
        const balStr =
          acc.balance !== null && acc.balance !== undefined && Number.isFinite(Number(acc.balance))
            ? fmtCurrencyExact(Number(acc.balance))
            : "—";
        const balDateSuffix = acc.balance_date ? ` (${escapeHtml(acc.balance_date)})` : "";
        const resolvedMap = WC.ui.resolveDialogAccountSelect("simplefin-preview-map", {
          selectedAccountId: matchedId > 0 ? String(matchedId) : "",
          fallbackAccountId: fallbackId > 0 ? String(fallbackId) : "",
        });
        return `
          <tr>
            <th scope="row">${escapeHtml(dispLabel)}</th>
            <td class="num-col">${balStr}${balDateSuffix}</td>
            <td class="num-col">${Number(acc.tx_count || 0)}</td>
            <td>
              <select data-sfin-map-id="${escapeHtml(sfinId)}" aria-label="Target Ebenezer Money account for ${escapeHtml(
          dispLabel
        )}">${resolvedMap.html}</select>
            </td>
          </tr>
        `;
      })
      .join("");

    prevWrap.innerHTML = `
      ${warnHtml}
      <div tabindex="0" role="region" aria-label="Discovered SimpleFIN accounts" class="table-wrapper">
        <table class="data-table">
          <thead>
            <tr>
              <th>Discovered account</th>
              <th class="num-col">Statement balance</th>
              <th class="num-col">Entries</th>
              <th>Import into Ebenezer Money account</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;
    prevWrap.hidden = false;
    if (singleWrap) {
      singleWrap.hidden = true;
    }
  }

  function isDelimitedTextStatementFile(fileObj) {
    if (!fileObj) return false;
    const fname = String(fileObj.name || "").trim().toLowerCase();
    if (/\.(ofx|qfx)$/.test(fname)) return false;
    if (/\.(csv|tsv|txt)$/.test(fname)) return true;
    const ftype = String(fileObj.type || "").trim().toLowerCase();
    return ftype === "text/csv" || ftype === "text/tab-separated-values" || ftype === "text/plain";
  }

  function syncImportCsvPreviewCallout() {
    const callout = document.getElementById("import-csv-preview-callout");
    if (!callout) return;
    const fileInp = document.getElementById("import-file");
    const chosenFile = fileInp && fileInp.files && fileInp.files[0];
    callout.hidden = !isDelimitedTextStatementFile(chosenFile);
  }

  function registerImportDialogs() {
    WC.registerDialogDefaults("import-dialog", {
      file: "",
      setup_token: "",
    });

    WC.registerDialogHook("import-dialog", {
      afterOverrides(dialog) {
        WC.ui.clearImportDiagnosticAccordion(dialog);
        const fileInp = document.getElementById("import-file");
        if (fileInp) {
          try {
            fileInp.value = "";
          } catch (_) {
            // file inputs reject non-empty programmatic values
          }
          if ("files" in fileInp && Array.isArray(fileInp.files)) {
            fileInp.files = [];
          }
        }
        syncImportCsvPreviewCallout();
        const sfEnabled = Boolean(WC.ui.getExternalSourceSettings().simplefinEnabled);
        const sfBtn = document.getElementById("btn-import-pull-simplefin");
        const sfHint = document.getElementById("import-simplefin-disabled-hint");
        if (sfBtn) sfBtn.disabled = !sfEnabled;
        if (sfHint) sfHint.hidden = sfEnabled;
      },
    });

    WC.registerDialogDefaults("simplefin-dialog", {
      setup_token: "",
    });

    WC.registerDialogHook("simplefin-dialog", {
      afterOverrides(dialog) {
        resetSimplefinPreviewUi();
        syncSimplefinSavedCredentialsBanner();
        if (dialog) {
          dialog.querySelectorAll("[data-dialog-error]").forEach((b) => {
            b.hidden = true;
            b.textContent = "";
          });
        }
      },
    });
  }

  function bindImportDialogListeners() {
    // Global CSV mapper button inside import-dialog
    document.getElementById("import-file")?.addEventListener("change", () => {
      syncImportCsvPreviewCallout();
      const importDlg = document.getElementById("import-dialog");
      if (importDlg) {
        importDlg.querySelectorAll("[data-dialog-error]").forEach((b) => {
          b.hidden = true;
          b.textContent = "";
        });
        WC.ui.clearImportDiagnosticAccordion(importDlg);
      }
    });

    document.getElementById("btn-open-program-migration-from-import")?.addEventListener("click", () => {
      const importDlg = document.getElementById("import-dialog");
      if (importDlg && typeof importDlg.close === "function") importDlg.close();
      openAppDialog("program-migration-dialog");
    });

    document.getElementById("btn-import-pull-simplefin")?.addEventListener("click", () => {
      if (!WC.ui.getExternalSourceSettings().simplefinEnabled) return;
      const importDlg = document.getElementById("import-dialog");
      const selAcctVal = document.getElementById("import-account")?.value || "";
      if (importDlg && typeof importDlg.close === "function") importDlg.close();
      openAppDialog(
        "simplefin-dialog",
        selAcctVal && Number(selAcctVal) > 0 ? { account_id: String(selAcctVal) } : {}
      );
      const sfInp = document.getElementById("simplefin-token");
      if (sfInp && typeof sfInp.focus === "function") sfInp.focus();
    });

    document.getElementById("btn-simplefin-preview")?.addEventListener(
      "click",
      runUiAsync(async () => {
        const sfForm = document.querySelector("#simplefin-dialog .inline-simplefin-form");
        const tokInp = document.getElementById("simplefin-token");
        const tok = String(tokInp?.value || "").trim();
        const hasCreds = Boolean(WC.state.payload?.user_profile?.has_simplefin_credentials);
        if (!tok && !hasCreds) {
          if (sfForm) {
            showFormError(
              sfForm,
              "Paste your SimpleFIN setup token or access link to preview discovered accounts."
            );
          }
          return;
        }
        if (sfForm) {
          sfForm.querySelectorAll("[data-dialog-error]").forEach((b) => {
            b.hidden = true;
            b.textContent = "";
          });
        }
        try {
          await withGlobalBusy("Discovering SimpleFIN accounts…", async () => {
            const reqBody = tok ? { setup_token: tok } : {};
            const res = await WC.api.request("/api/transactions/preview-simplefin", {
              method: "POST",
              body: JSON.stringify(reqBody),
            });
            if (WC.state.payload?.user_profile) {
              WC.state.payload.user_profile.has_simplefin_credentials = Boolean(
                res?.has_simplefin_credentials ?? true
              );
            }
            if (tokInp && res?.has_simplefin_credentials) {
              tokInp.value = "";
            }
            syncSimplefinSavedCredentialsBanner();
            WC.ui.renderHeader?.();
            WC.ui.syncExternalSourcesDynamicState?.();
            renderSimplefinPreviewAccounts(res?.accounts || [], res?.warnings || []);
          });
        } catch (err) {
          if (sfForm) {
            showFormError(sfForm, (err && (err.userMessage || err.message)) || String(err));
          }
        }
      })
    );

    document.getElementById("btn-simplefin-disconnect")?.addEventListener(
      "click",
      runUiAsync(async () => {
        const sfForm = document.querySelector("#simplefin-dialog .inline-simplefin-form");
        try {
          await withGlobalBusy("Disconnecting saved SimpleFIN link…", async () => {
            await WC.api.request("/api/transactions/simplefin-credentials", {
              method: "DELETE",
            });
            if (WC.state.payload?.user_profile) {
              WC.state.payload.user_profile.has_simplefin_credentials = false;
            }
            resetSimplefinPreviewUi();
            syncSimplefinSavedCredentialsBanner();
            await WC.api.refreshAccountsOrDeferDashboard({ resetDirtyForms: false });
            WC.ui.renderHeader?.();
            WC.ui.syncExternalSourcesDynamicState?.();
            showNotice("Disconnected saved SimpleFIN link.", false);
          });
        } catch (err) {
          if (sfForm) {
            showFormError(sfForm, (err && (err.userMessage || err.message)) || String(err));
          }
        }
      })
    );

    document.addEventListener(
      "click",
      runUiAsync(async (e) => {
        const switchProgBtn = e.target.closest(
          "#btn-open-program-migration-from-import, [data-switch-to-program-migration]"
        );
        if (switchProgBtn) {
          const dlg = switchProgBtn.closest("dialog");
          if (dlg && typeof dlg.close === "function") dlg.close();
          await openAppDialog("program-migration-dialog");
          return;
        }
        const mapperBtn = e.target.closest("[data-open-csv-mapper]");
        if (!mapperBtn) return;
        const modeAttr = String(mapperBtn.getAttribute("data-open-csv-mapper") || "").toLowerCase();
        const wantPaste = modeAttr === "paste";
        const form = mapperBtn.closest("form");
        const acctSel = form ? form.querySelector('select[name="account_id"]') : null;
        const fileInp = form ? form.querySelector('input[name="file"]') : null;
        const chosenFile = !wantPaste && fileInp && fileInp.files && fileInp.files[0];
        const dlg = mapperBtn.closest("dialog");
        if (dlg && typeof dlg.close === "function") dlg.close();
        await WC.modals.openEbenezerCsvMapper({
          accountId: acctSel ? Number(acctSel.value) : Number(S.ACTIVE_TARGET_ACCOUNT_ID || 0),
          csvText: "",
          fileObj: chosenFile || null,
          filename: chosenFile
            ? chosenFile.name
            : wantPaste
            ? "pasted_transactions.csv"
            : "statement.csv",
          initialMode: wantPaste ? "paste" : "file",
        });
      })
    );
  }

  async function submitImportForm(form) {
          const fd = new FormData(form);
          const acctId = Number(fd.get("account_id"));
          const fileObj = fd.get("file");
          if (!fileObj || !(fileObj instanceof File)) return;
          try {
            await withGlobalBusy(`Importing statement "${fileObj.name}"…`, async () => {
              const res = await WC.api.importFile({
                accountId: acctId,
                filename: fileObj.name,
                fileObj,
              });
              const targetIds = Array.isArray(res.target_account_ids)
                ? res.target_account_ids
                : [];
              if (acctId <= 0 || targetIds.length > 1) {
                S.SELECTED_REGISTER_ACCOUNT_ID = "all";
                S.ACTIVE_TARGET_ACCOUNT_ID = Number(res.account_id || targetIds[0] || 0) || null;
              } else {
                const resolvedAcctId = Number(res.account_id || acctId);
                S.SELECTED_REGISTER_ACCOUNT_ID = String(resolvedAcctId);
                S.ACTIVE_TARGET_ACCOUNT_ID = resolvedAcctId;
              }
              S.SELECTED_REGISTER_CATEGORY = "all";
              S.SELECTED_EXACT_CATEGORY_KEY = "";
              S.REGISTER_SEARCH_QUERY = "";
              S.REGISTER_QUERY_RESULT = null;
              closeFormDialog(form);
              await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
              if (WC.state.activeTab === "accounts") {
                await A.fetchFilteredRegisterTransactions();
              }
              const createdCnt = Array.isArray(res.accounts_created)
                ? res.accounts_created.length
                : 0;
              const createdNote =
                createdCnt > 0
                  ? `, ${createdCnt} new account${createdCnt === 1 ? "" : "s"} created`
                  : "";
              const xferNote = formatMatchedTransfersSuffix(res);
              const warnNote =
                res.warnings && res.warnings.length > 0 ? ` Note: ${res.warnings[0]}` : "";
              const importedCnt = Number(res.imported_count || 0);
              showNotice(
                `Imported ${importedCnt} ${
                  importedCnt === 1 ? "entry" : "entries"
                } (${res.deduplicated_count} duplicates skipped${createdNote})${xferNote}.${warnNote}`,
                false
              );
            });
          } catch (importErr) {
            if (importErr.payload && importErr.payload.line_errors) {
              closeFormDialog(form);
              await WC.modals.openEbenezerCsvMapper({
                accountId: acctId,
                csvText: "",
                fileObj,
                filename: fileObj.name,
                initialErrorPayload: importErr.payload,
              });
            } else {
              showFormError(form, `Statement import failed: ${importErr.message}`);
              if (importErr.payload && importErr.payload.diagnostic_report) {
                WC.ui.populateImportDiagnosticAccordion(
                  form,
                  importErr.payload.diagnostic_report,
                  importErr.payload.support_email
                );
              }
            }
          }
  }

  async function submitSimplefinForm(form) {
          const fd = new FormData(form);
          const tok = String(fd.get("setup_token") || "").trim();
          const hasCreds = Boolean(WC.state.payload?.user_profile?.has_simplefin_credentials);
          const prevWrap = document.getElementById("simplefin-preview-container");
          const mapSelects =
            prevWrap && !prevWrap.hidden
              ? Array.from(prevWrap.querySelectorAll("select[data-sfin-map-id]"))
              : [];

          let bodyObj;
          let focusAcctId = null;
          if (mapSelects.length > 0) {
            const accountMappings = {};
            const mappedTargetIds = [];
            mapSelects.forEach((sel) => {
              const sfinId = String(sel.getAttribute("data-sfin-map-id") || "").trim();
              const targetId = Number(sel.value || 0);
              if (sfinId) {
                accountMappings[sfinId] = targetId > 0 ? targetId : 0;
                if (targetId > 0) mappedTargetIds.push(targetId);
              }
            });
            if (mappedTargetIds.length === 0) {
              throw new Error(
                "Choose at least one Ebenezer Money account in the mapping list before pulling entries."
              );
            }
            if (!tok && !hasCreds) {
              throw new Error("Paste your SimpleFIN setup token or access link first.");
            }
            bodyObj = { account_mappings: accountMappings };
            if (tok) {
              if (tok.startsWith("http")) bodyObj.access_url = tok;
              else bodyObj.setup_token = tok;
            }
            focusAcctId = mappedTargetIds.length === 1 ? mappedTargetIds[0] : "all";
          } else {
            const acctId = Number(fd.get("account_id"));
            if (!acctId || acctId <= 0) {
              throw new Error("Add or unhide an account first before pulling bank entries.");
            }
            if (!tok && !hasCreds) {
              throw new Error("Paste your SimpleFIN setup token or access link to pull entries.");
            }
            bodyObj = { account_id: acctId };
            if (tok) {
              if (tok.startsWith("http")) bodyObj.access_url = tok;
              else bodyObj.setup_token = tok;
            }
            focusAcctId = acctId;
          }

          await withGlobalBusy("Pulling read-only SimpleFIN activity…", async () => {
            const sfRes = await WC.api.request("/api/transactions/import-simplefin", {
              method: "POST",
              body: JSON.stringify(bodyObj),
            });
            if (focusAcctId === "all") {
              S.SELECTED_REGISTER_ACCOUNT_ID = "all";
            } else if (focusAcctId) {
              S.SELECTED_REGISTER_ACCOUNT_ID = String(focusAcctId);
              S.ACTIVE_TARGET_ACCOUNT_ID = Number(focusAcctId);
            }
            S.SELECTED_REGISTER_CATEGORY = "all";
            S.SELECTED_EXACT_CATEGORY_KEY = "";
            S.REGISTER_SEARCH_QUERY = "";
            S.REGISTER_QUERY_RESULT = null;
            resetSimplefinPreviewUi();
            closeFormDialog(form);
            if (WC.state.payload?.user_profile && sfRes?.has_simplefin_credentials !== undefined) {
              WC.state.payload.user_profile.has_simplefin_credentials = Boolean(
                sfRes.has_simplefin_credentials
              );
            }
            await WC.api.refreshAccountsOrDeferDashboard({ skipRegisterFetch: true });
            WC.ui.renderHeader?.();
            WC.ui.syncExternalSourcesDynamicState?.();
            if (WC.state.activeTab === "accounts") {
              await A.fetchFilteredRegisterTransactions();
            }
            const sfXferNote = formatMatchedTransfersSuffix(sfRes);
            const sfWarns = Array.isArray(sfRes?.warnings) ? sfRes.warnings.filter(Boolean) : [];
            const sfWarnNote = sfWarns.length > 0 ? ` Note: ${sfWarns[0]}` : "";
            showNotice(
              `Bank pull complete (${sfRes?.imported_count ?? 0} imported)${sfXferNote}.${sfWarnNote}`,
              sfWarns.length > 0
            );
          });
  }

  Object.assign(A, {
    formatMatchedTransfersSuffix,
    setupArchivePreviewDialog,
    setupProgramMigrationDialog,
    setupCsvMapperDialog,
    resetSimplefinPreviewUi,
    syncSimplefinSavedCredentialsBanner,
    renderSimplefinPreviewAccounts,
    registerImportDialogs,
    bindImportDialogListeners,
    submitImportForm,
    submitSimplefinForm,
  });
})();
