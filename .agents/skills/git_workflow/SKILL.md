---
name: git_workflow
description: Version control protocols, local branching/commit/worktree guardrails, and pre-completion inspection procedures for Ebenezer Money.
---

# Git Workflow & Version Control Guardrails

I follow this skill to manage local version control checkpoints, parallel worktrees (`workspace:"share"`), read-only diff audits, and pre-completion checks across standalone `Ebenezer Money`.

---

## 1. Core Invariants: Safe Local Git & Remote Protection

1. **User-Requested Commits on `main` vs. Branch Merges (Protecting IDE `Accept`/`Reject`)**:
   - On `main` (`Workspace="inherit"`), **never** auto-run `git add` / `git commit` in the same turn as `edit_file` or `write_file` unless the user explicitly asks to commit: leave verified edits uncommitted so Antigravity IDE's `Accept` / `Reject` review bar stays 100% aligned with `HEAD`.
   - When explicitly asked to commit (or inside an isolated `Workspace="share"` worker branch prior to merge), keep commits atomic and descriptive (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`) and verify `git status -s` beforehand so temporary `.db`, `.db-wal`, `.db-shm`, or scratch files are never staged.
2. **Remote Push & Destructive History Protection**:
   - Never execute `git push` or `git push --force` unless the user explicitly asks to push to a remote.
   - Never execute destructive commands that discard uncommitted user work (`git reset --hard`, `git checkout .`, `git restore .`, `git clean -fd`) without explicit user confirmation.
3. **`Workspace="inherit"` Default vs. Multi-Writer `Workspace="share"` & IDE `Accept`/`Reject` Safety**:
   - Default single-writer subagents and 1-Builder `/teamwork` runs to `Workspace="inherit"` so edits target the repository working tree directly.
   - Reserve `Workspace="share"` strictly for **`2+` concurrent writers** editing genuinely disjoint files (`0` shared spine files) or when explicitly requested. Inside `Workspace="share"`, symlink the primary repository `.venv` if absent (removing the untracked symlink before committing) and commit verified changes on the worktree branch before merging into `main`.
   - **Never auto-kill `Workspace="share"` subagents right after merge**: killing a `Workspace="share"` subagent deletes its worktree path while IDE `Accept`/`Reject` entries still reference it. Completed idle subagents cost `0` tokens; prune worktrees only when explicitly asked.

---

## 2. 4-Tier Non-Blocking Delegation Routing

Unless the user explicitly requests a specific execution mode, route tasks across four tiers:

| Tier | Task Shape | Default Execution Mode | Rationale |
| :--- | :--- | :--- | :--- |
| **Tier 1** | Quick Q&A, read-only lookup, or surgical edit (`≤ 3` files, no full `run_affected_tests.py` sweep) | **Inline in main chat** | `< 1–2` min turnaround with zero cold-start overhead. |
| **Tier 2** | Standard feature, bugfix, refactor, or executing an audited remediation plan (`> 3` files, single writer) | **1 `self` subagent (`Workspace="inherit"`) + 1 final read-only `self` Verifier (`0` workspace edits)** | Edits workspace files directly for IDE `Accept`/`Reject` while letting the Verifier run independent `scratch/` counter-oracles. |
| **Tier 3** | Multi-slice read-only Release Candidate audits or greenfield high-stakes architecture builds | **Staged read-only `run_workflow` (`type_name="self"`, `workspace="inherit"`) for RC audits; `/teamwork` (`Workspace="inherit"`) for greenfield builds** | Gives every RC slice an isolated context window with executable `scratch/` fuzzers while keeping `/teamwork` for greenfield builds. |
| **Tier 4** | `2+` concurrent writers on genuinely disjoint slices (`0` shared spine files) | **`Workspace="share"` per concurrent writer (`swarm` / `run_workflow` / parallel subagents)** | True horizontal write parallelism without 3-way merge collisions. |

* **Shared-Spine Conflict Guardrail**: Sequence writers in `Workspace="inherit"` whenever both touch shared spine files (`ebenezer/database.py`, `ebenezer/models.py`, `ebenezer/main.py`, `ebenezer/templates/index.html`).
* **Orphaned Test-Process Reap on Worker Kill**: Before spawning a replacement worker after a timeout/kill, inspect `ps -eo pid,command | grep -E "pytest|run_scenario\.js"` and terminate orphaned test children so they do not starve `-n $((CORES - 2))` workers.
* **Zero Mid-Wave GUI or Release Sweeps**: Intermediate waves run only targeted unit/oracle tests (`-n $((CORES - 2)) --dist worksteal`), deferring the 10-suite `--gui` gate and `--release` sweep until final completion.
* **Single Active Antigravity Host Guardrail**: Do not attach both the Antigravity IDE and Desktop App to the same active conversation while a turn or subagent is running.

---

## 3. Git Operations Matrix

| Git Operation | Permission | Operational Purpose & Constraints |
| :--- | :--- | :--- |
| `git status` / `git diff` / `git log` / `git branch` | **PERMITTED** | Auditing working tree state, diff hunks, and commit history. |
| `git add` / `git commit` | **PERMITTED** | Creating verified local checkpoints when requested or on worktree branches. |
| `git checkout -b` / `git merge` / `git cherry-pick` / `git worktree` | **PERMITTED** | Managing local feature branches and isolated workspaces. |
| `git tag` / `gh release` | **RESTRICTED** | Leave routine app/UI/site per-commit `PATCH` bumps untagged; create annotated `vX.Y.Z` tags and GitHub Releases on `MINOR`/`MAJOR` milestones, on `PATCH` releases that modify `ebenezer/mcp/*` schemas or `server.json` (so GHCR publishes `:<X.Y.Z>` + `:<X.Y>`, `publish-mcp-registry` updates `registry.modelcontextprotocol.io`, and Glama release SemVers match GitHub), or on explicit user request. |
| `git push` | **RESTRICTED** | Execute ONLY when explicitly requested by the user; when pushing `main` or `vX.Y.Z` tags, verify `.github/workflows/docker-publish.yml` succeeds (`gh run watch --exit-status`) and NEVER run manual single-arch `docker push` to GHCR. |
| `git reset --hard` / `git clean -fd` / `git rebase` | **RESTRICTED** | Execute ONLY with explicit user confirmation so uncommitted work is never lost. |

---

## 4. Standard Pre-Completion & Commit Protocol (Definition of Done)

```mermaid
flowchart TD
    A["1. Implementation, Patch Version Bump (+1) & CHANGELOG.md Sync"] --> B["2. Affected or Parallel Test Suites\n(scripts/run_affected_tests.py / pytest -n cores-2)"]
    B --> C["3. Static Code & Import Audit\n(autoflake --check)"]
    C --> D["4. Working Tree Audit\n(git status -s)"]
    D --> E["5. Recursive Adversarial Diff Audit\n(git diff -> Convergence Ledger)"]
    E --> F["6. Local Commit (if requested/worktree) & Report"]
```

0. **Per-Commit `PATCH` Version Bump & `CHANGELOG.md` Sync**: Before completing any tracked repository edit, check `git diff HEAD -- ebenezer/__init__.py`. If `__version__` is unchanged since `HEAD`, bump `PATCH` by `+1` (`0.11.x -> 0.11.(x+1)`) in [`ebenezer/__init__.py`](../../../ebenezer/__init__.py) (updating `README.md` release badges) and prepend a `## v0.11.(x+1)` summary section to [`CHANGELOG.md`](../../../CHANGELOG.md) so `git pull` upgrades trigger `desktop.py`'s background server restart and carry complete notes; if `__version__` is already bumped in the uncommitted working tree across multi-turn edits, update that top `CHANGELOG.md` section rather than bumping twice before a commit (reserve `MINOR` bumps strictly for `DB_SCHEMA_MIGRATIONS` or explicit minor releases).
1. **Test Verification**: Execute `.venv/bin/python scripts/run_affected_tests.py` across all-but-2 CPU cores (`--gui` / `--gui-only` once at UI completion; `--release` before SemVer releases or on request) to 100% pass status.
2. **Static Quality Check**: Run `.venv/bin/python -m autoflake --check --remove-all-unused-imports --ignore-init-module-imports` on modified Python files.
3. **Working Tree Inspection**: Run `git status -s` to verify no temporary `.db`, `.db-wal`, `.db-shm`, or scratch files remain untracked in the repository root.
4. **Recursive Adversarial Diff Audit**: Audit every modified hunk against project-wide invariants (syncing docs strictly when architectural/schema/API/packaging/invariant contracts changed per [self_documentation](../self_documentation/SKILL.md)) and produce the **Convergence Ledger**.
5. **Commit / Present to Developer & Verify Automatic GHCR Container Sync on `git push`**:
   - Leave `main` edits uncommitted unless asked (never `git push` unless asked) and summarize verified changes, test counts, and the Convergence Ledger.
   - **Automated GHCR Container Sync (`ghcr.io/ebenezermoneyllc/ebenezer`)**: Because every tracked commit bumps [`ebenezer/__init__.py`](../../../ebenezer/__init__.py) (`ebenezer/**`), pushing to `main` (or pushing an annotated `vX.Y.Z` tag) automatically triggers [`.github/workflows/docker-publish.yml`](../../../.github/workflows/docker-publish.yml) to build native `linux/amd64` (`ubuntu-latest`) and `linux/arm64` (`ubuntu-24.04-arm`) digests, run the live container `HEALTHCHECK` + `--print-passcode` + `POST /api/auth/unlock` gate, and update `ghcr.io/ebenezermoneyllc/ebenezer:latest` and `:sha-<7char>` (plus `:X.Y.Z` and `:X.Y` on `vX.Y.Z` tags).
   - **Mandatory CI Watch & Zero Manual Local `docker push`**: Never run manual `docker push` to `ghcr.io/ebenezermoneyllc/ebenezer` from a local workstation (which would overwrite the multi-arch manifest list with a single-arch image). Whenever executing an explicitly requested `git push` to `main` or a `vX.Y.Z` tag that touches container inputs (`ebenezer/**`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `pyproject.toml`, `requirements.lock`, `LICENSE`, or `.github/workflows/docker-publish.yml`), verify the triggered `docker-publish.yml` run completes green via `gh run list --workflow=docker-publish.yml` and `gh run watch <run-id> --exit-status` so the published GHCR container always stays 100% up to date with `main`.
