# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub Issues or Discussions.

Report suspected vulnerabilities privately using one of these channels:

1. **GitHub Private Vulnerability Reporting:** [Open a private security advisory](https://github.com/ebenezermoneyllc/ebenezer/security/advisories/new) on `ebenezermoneyllc/ebenezer`.
2. **Email:** Send details to [support@ebenezermoney.com](mailto:support@ebenezermoney.com) with `[SECURITY]` in the subject line.

Include the commit SHA or release tag (such as `v0.10.0`), your operating system and Python or Docker version, minimal reproduction steps, and the affected endpoint or file path. **Never include real household `.db` files, bank statements, account numbers, or SimpleFIN tokens in any report.**

## Bug Bounty Policy

Ebenezer Money is free Fair Source software maintained by Ebenezer Money LLC. **There is no paid bug bounty program**, and I cannot offer cash rewards for vulnerability submissions. Validated fixes are credited in release notes unless you prefer to remain anonymous.

## Threat Model & Scope

Ebenezer Money is a single-household, local-first desktop and self-hosted application designed to bind to `127.0.0.1` by default (or run behind an authenticated private VPN/LAN such as Tailscale or WireGuard).

### In Scope

* Cross-Site Scripting (XSS) or HTML injection via untrusted `CSV`, `TSV`, `OFX`, `QFX`, `Moneydance`, `Quicken`, `SimpleFIN`, or `ebenezer_backup_v1` JSON inputs
* Cross-Site Request Forgery (CSRF), DNS rebinding, or Origin/Host validation bypasses against the local `127.0.0.1` FastAPI server
* Path traversal, arbitrary file read/write, or command execution via statement uploads, backup restores, or API endpoints
* SQL injection or data corruption across SQLite queries
* Unintended outbound network transmission of household register, balance, or credential data

### Out of Scope

* Attacks requiring existing local OS user or root file access on the host machine (where the attacker can already read local files or memory directly)
* Exposing the unauthenticated single-household web server directly to the public internet against deployment documentation
* Denial-of-service from intentionally huge local files imported by the machine's own user
* Automated scanner output without a concrete, reproducible proof of concept against this codebase
