# Third-Party Open-Source Licenses & Dependency Compliance Ledger

I maintain this ledger to audit, attribute, and enforce open-source license compatibility across every third-party Python package, transitive runtime/development dependency, standard-library module, vendored JavaScript bundle, and third-party statement fixture used in **Ebenezer Money** ([`LICENSE`](../LICENSE) — Functional Source License, Version 1.1, Apache 2.0 Future License (`FSL-1.1-ALv2`) — Copyright © 2026 Ebenezer Money LLC).

Automated verification runs on every build and dependency edit via `tests/test_license_compliance.py` in the public repository, inspecting repository-wide Python AST imports across `ebenezer/`, `scripts/`, and `tests/`, [`pyproject.toml`](../pyproject.toml), [`requirements.lock`](../requirements.lock), `.venv` distribution metadata (`importlib.metadata`), [`Dockerfile`](../Dockerfile), and `ebenezer/static/vendor/`.

* **Active Dependency Summary**:
    * **Direct Runtime Dependencies (`pyproject.toml` `[project.dependencies]`)**: `9` packages
    * **Transitive Runtime Dependencies (`requirements.lock`)**: `18` packages (`27` pinned runtime packages total)
    * **Development & Test Dependencies (`pyproject.toml` `[project.optional-dependencies]`)**: `5` direct + `6` transitive = `11` development-only packages (`38` active runtime + development Python packages total)
    * **PEP 517 Build-Backend Dependencies (`pyproject.toml` `[build-system]`)**: `2` isolated build-time packages (`setuptools`, `wheel`)
    * **Python Standard Library Modules Imported**: `74` modules (`PSF-2.0`)
    * **Vendored Frontend Assets, Build-Time Fonts & Test Fixtures**: `1` offline charting bundle (`plotly.js 2.27.0`, `MIT`) + `2` build-time wordmark fonts (`Roboto 2.138` Medium/Bold, `Apache-2.0`) + `10` OFX/QFX statement test fixtures (`MIT`)
    * **Pruned Zero-Import Dependencies**: `matplotlib`, `Pillow`, and `requests` (along with their `7` exclusive transitive dependencies `contourpy`, `cycler`, `fonttools`, `kiwisolver`, `pyparsing`, `charset-normalizer`, and `urllib3`) have `0` AST imports across the codebase and were removed from `pyproject.toml` and excluded from `requirements.lock`.

---

## 1. Compliance Policy, Permissive Allowlist & Forbidden Licenses

Ebenezer Money's software source code is distributed under the **Functional Source License, Version 1.1, Apache 2.0 Future License (`FSL-1.1-ALv2`)** ([`LICENSE`](../LICENSE), `Copyright © 2026 Ebenezer Money LLC`), which converts each software release to `Apache-2.0` two years after release, while first-party editorial financial guides in `ebenezer/data/guides/*` are licensed separately under `CC BY-NC-ND 4.0` ([`ebenezer/data/guides/LICENSE.md`](../ebenezer/data/guides/LICENSE.md)). Every bundled or imported third-party component must permit `FSL-1.1-ALv2` and future `Apache-2.0` software distribution without copyleft relicensing obligations.

### Approved Permissive SPDX Allowlist

I approve the following OSI-approved permissive and public-domain-equivalent SPDX licenses for runtime, build, test, and vendored dependencies, subject to retaining upstream copyright and license notices:

* `MIT` — MIT License
* `MIT-0` — MIT No Attribution License
* `MIT-CMU` — CMU License / Historical Permission Notice and Disclaimer (PIL / Pillow)
* `BSD-2-Clause` — BSD 2-Clause "Simplified" License
* `BSD-3-Clause` — BSD 3-Clause "New" or "Revised" License
* `Apache-2.0` — Apache License, Version 2.0
* `ISC` — ISC License
* `PSF-2.0` — Python Software Foundation License Version 2.0
* `0BSD` — BSD Zero Clause License
* `Zlib` — zlib / libpng License
* `CC0-1.0` — Creative Commons Zero v1.0 Universal

### Audited File-Level Exception — Unmodified CA Root Certificate Bundle (`certifi` — `MPL-2.0`)

* **`certifi` (`MPL-2.0`)**: `certifi` (`https://github.com/certifi/python-certifi`) distributes Mozilla's unmodified `cacert.pem` bundle of public X.509 Certificate Authority root certificates (`certdata.txt`), required by `httpx`, `httpcore`, and `curl_cffi` for outbound TLS verification.
* **Legal Compatibility (`MPL-2.0` §3.3 — *Distribution of a Larger Work*)**: Mozilla Public License 2.0 applies file-level weak copyleft solely to modified MPL-covered files (`§1.10`, `§3.1`) and explicitly permits combining unmodified MPL-covered files into a commercial *Larger Work* under commercial license terms (`§3.3`), provided the MPL-covered package remains unmodified and upstream source availability (`https://github.com/certifi/python-certifi`) is disclosed. Ebenezer Money never modifies `certifi` or `cacert.pem`. Any other `MPL-2.0` package requires an explicit legal audit before adoption and is rejected by default in `tests/test_license_compliance.py`.

### Strictly Forbidden Licenses

I strictly prohibit adding, importing, linking, or vendoring code or fixtures under any of the following license families (unless dual-licensed via an explicit SPDX `OR` expression with an approved permissive license above, where Ebenezer Money elects the permissive license):

* **Strong & Network Copyleft**: `GPL-1.0*`, `GPL-2.0*`, `GPL-3.0*`, `AGPL-1.0*`, `AGPL-3.0*`, `SSPL-1.0`, `EUPL-*`, `OSL-3.0`, `CPAL-1.0`, `Sleepycat`
* **Library / Weak Copyleft (Unapproved for Commercial Release Bundling)**: `LGPL-2.0*`, `LGPL-2.1*`, `LGPL-3.0*`, `EPL-1.0`, `EPL-2.0`, `CDDL-1.0`, `CDDL-1.1`
* **Share-Alike, Non-Commercial & Source-Available Licenses**: `CC-BY-SA-*`, `CC-BY-NC*`, `CC-BY-ND*`, `Commons Clause`, `BUSL-1.1`, `PolyForm-*`, `Elastic-2.0`

### Mandatory Pre-Import & Pre-Vendor Gate

Whenever I add a third-party `import X` / `from X import ...` statement, update [`pyproject.toml`](../pyproject.toml) or [`requirements.lock`](../requirements.lock), or vendor a file into `ebenezer/static/vendor/`, `scripts/brand/fonts/`, or `tests/fixtures/`, I verify its upstream license against the allowlist above and record it in this document in the same commit. `tests/test_license_compliance.py` enforces 100% synchronization automatically on every CI run.

---

## 2. Table 1 — Direct Runtime Python Imports & `pyproject.toml` Dependencies

All `9` direct runtime dependencies declared in `[project.dependencies]` of [`pyproject.toml`](../pyproject.toml) and pinned in [`requirements.lock`](../requirements.lock):

| Import Name | PyPI Package | Spec in `pyproject.toml` | Pinned Version (`requirements.lock`) | SPDX License | Copyright & Upstream URL | Where Used in Ebenezer Money |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `curl_cffi` | `curl_cffi` | `curl_cffi>=0.7.0` | `0.17.1` | `MIT` | Copyright (c) 2018 multippt; 2022 curl_cffi developers — https://github.com/lexiforest/curl_cffi | `ebenezer/market_data.py` (Yahoo Finance EOD quote & `^IRX` TLS client), `tests/test_historical_data.py` |
| `fastapi` | `fastapi` | `fastapi>=0.110.0` | `0.168.1` | `MIT` | Copyright (c) 2018 Sebastián Ramírez — https://github.com/fastapi/fastapi | `ebenezer/main.py` (ASGI REST routes, middleware, static/template serving), `tests/*` (`TestClient`) |
| `httpx` | `httpx` | `httpx>=0.27.0` | `0.29.0` | `BSD-3-Clause` | Copyright © 2019 Encode OSS Ltd — https://github.com/encode/httpx | `ebenezer/simplefin_sync.py` (read-only SimpleFIN Bridge), `ebenezer/finance/historical_data.py`, `tests/*` |
| `jinja2` *(implicit)* | `Jinja2` | `jinja2>=3.1.3` | `3.1.6` | `BSD-3-Clause` | Copyright 2007 Pallets — https://github.com/pallets/jinja | Loaded at runtime by `fastapi.templating.Jinja2Templates` in `ebenezer/main.py` to render `ebenezer/templates/index.html` |
| `python_multipart` *(implicit)* | `python-multipart` | `python-multipart>=0.0.9` | `0.0.34` | `Apache-2.0` | Copyright (c) Andrew Dunham & Kludex — https://github.com/Kludex/python-multipart | Loaded at runtime by FastAPI `Form(...)`, `File(...)`, and `UploadFile` endpoints in `ebenezer/main.py` for read-only statement imports |
| `numpy` | `numpy` | `numpy>=1.26.0` | `2.5.5` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | Copyright (c) 2005–2025 NumPy Developers — https://github.com/numpy/numpy | `ebenezer/finance/*` (64-bit vectorized simulation, Bellman DP tensors, Monte Carlo cones, trend rules), `ebenezer/market_data.py`, `ebenezer/snapshot_sync.py`, `scripts/guides/*`, `tests/*` |
| `pandas` | `pandas` | `pandas>=2.2.0` | `3.1.2` | `BSD-3-Clause` | Copyright (c) 2008–2011 AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team; 2011–2026 Open source contributors — https://github.com/pandas-dev/pandas | `ebenezer/finance/*` (daily EOD series alignment & backtests), `ebenezer/market_data.py`, `ebenezer/ticker_metadata.py`, `scripts/guides/*`, `tests/*` |
| `pydantic` | `pydantic` | `pydantic>=2.6.0` | `2.14.4` | `MIT` | Copyright (c) 2017–present Pydantic Services Inc. and contributors — https://github.com/pydantic/pydantic | `ebenezer/models.py` (finite request/response schemas), `ebenezer/finance/decumulation_cone_engine.py`, `ebenezer/finance/swr_matrix_sweep.py`, `tests/test_api_and_snapshot.py` |
| `uvicorn` | `uvicorn` | `uvicorn>=0.27.0` | `0.57.0` | `BSD-3-Clause` | Copyright © 2017–present Encode OSS Ltd — https://github.com/Kludex/uvicorn | Single-worker (`--workers 1`) ASGI server in `ebenezer/desktop.py`, `Dockerfile`, and live test harnesses (`tests/_gui_dom_harness.py`, `tests/test_mobile_viewport_and_responsive_layout.py`, `tests/e2e/_cdp_helper.py`) |

---

## 3. Table 2 — Development, Test & PEP 517 Build Dependencies

Development/test tools in `[project.optional-dependencies]` (`dev`) and isolated build-backend packages in `[build-system]` of [`pyproject.toml`](../pyproject.toml) (none of these packages are installed in production container or desktop runtime bundles):

| Import Name | PyPI Package | Spec in `pyproject.toml` | Installed Version | SPDX License | Copyright & Upstream URL | Role in Ebenezer Money |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `autoflake` *(CLI)* | `autoflake` | `autoflake>=2.2.0` | `2.4.0` | `MIT` | Copyright (C) Steven Myint — https://github.com/PyCQA/autoflake | Static unused-import checker (`python -m autoflake --check`) |
| `coverage` | `coverage` | `coverage>=7.5.0` | `7.18.0` | `Apache-2.0` | Copyright (c) 2001 Gareth Rees; 2004–present Ned Batchelder and contributors — https://github.com/coveragepy/coveragepy | Line & branch test coverage measurement engine (`--cov-branch`) |
| `pytest` | `pytest` | `pytest>=8.0.0` | `9.2.0` | `MIT` | Copyright (c) 2004 Holger Krekel and others — https://github.com/pytest-dev/pytest | Test framework across `tests/*` |
| `pytest_cov` *(pytest plugin)* | `pytest-cov` | `pytest-cov>=5.0.0` | `7.1.0` | `MIT` | Copyright (c) 2010 Meme Dough; Marc Schlaich and contributors — https://github.com/pytest-dev/pytest-cov | Parallel `pytest-xdist` (`-n auto`) coverage integration plugin |
| `xdist` *(pytest plugin)* | `pytest-xdist` | `pytest-xdist>=3.5.0` | `3.9.0` | `MIT` | Copyright (c) 2010 Holger Krekel and contributors — https://github.com/pytest-dev/pytest-xdist | Parallel test scheduler (`-n auto --dist worksteal`) |
| `setuptools` *(PEP 517)* | `setuptools` | `setuptools>=68.0` | *(PEP 517 build env)* | `MIT` | Copyright (c) Python Packaging Authority (PyPA) — https://github.com/pypa/setuptools | Build-time backend (`setuptools.build_meta`) in `[build-system]` |
| `wheel` *(PEP 517)* | `wheel` | `wheel` | *(PEP 517 build env)* | `MIT` | Copyright (c) 2012 Daniel Holth and contributors — https://github.com/pypa/wheel | Build-time wheel archive builder in `[build-system]` |

---

## 4. Table 3 — Transitive Python Dependencies (`requirements.lock` & `.venv`)

All `18` transitive runtime dependencies pinned in [`requirements.lock`](../requirements.lock) plus `6` transitive development/test-only dependencies in `.venv` (`24` transitive packages total):

| PyPI Package | Import Name | Scope | Version | SPDX License | Parent Dependency | Copyright & Upstream URL |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `annotated-doc` | `annotated_doc` | `Runtime (requirements.lock)` | `0.0.7` | `MIT` | `fastapi` | Copyright (c) 2025 Sebastián Ramírez — https://github.com/fastapi/annotated-doc |
| `annotated-types` | `annotated_types` | `Runtime (requirements.lock)` | `0.8.0` | `MIT` | `pydantic` | Copyright (c) 2022 the contributors — https://github.com/annotated-types/annotated-types |
| `anyio` | `anyio` | `Runtime (requirements.lock)` | `4.16.0` | `MIT` | `fastapi`, `httpx`, `starlette` | Copyright (c) 2018 Alex Grönholm — https://github.com/agronholm/anyio |
| `certifi` | `certifi` | `Runtime (requirements.lock)` | `2026.11.20` | `MPL-2.0` | `curl_cffi`, `httpcore`, `httpx` | Mozilla Root CA Bundle (`MPL-2.0` §3.3 unmodified file exception) — https://github.com/certifi/python-certifi |
| `cffi` | `cffi` | `Runtime (requirements.lock)` | `2.1.1` | `MIT-0` | `curl_cffi` | Armin Rigo, Maciej Fijalkowski — https://github.com/python-cffi/cffi |
| `click` | `click` | `Runtime (requirements.lock)` | `8.5.1` | `BSD-3-Clause` | `uvicorn` | Copyright 2014 Pallets — https://github.com/pallets/click |
| `h11` | `h11` | `Runtime (requirements.lock)` | `0.16.0` | `MIT` | `httpcore`, `uvicorn` | Copyright (c) 2016 Nathaniel J. Smith and contributors — https://github.com/python-hyper/h11 |
| `httpcore` | `httpcore` | `Runtime (requirements.lock)` | `1.0.9` | `BSD-3-Clause` | `httpx` | Copyright © 2020 Encode OSS Ltd — https://github.com/encode/httpcore |
| `idna` | `idna` | `Runtime (requirements.lock)` | `3.22` | `BSD-3-Clause` | `anyio`, `httpx` | Copyright (c) 2013–2026 Kim Davies and contributors — https://github.com/kjd/idna |
| `MarkupSafe` | `markupsafe` | `Runtime (requirements.lock)` | `3.0.4` | `BSD-3-Clause` | `Jinja2` | Copyright 2010 Pallets — https://github.com/pallets/markupsafe |
| `opentelemetry-api` | `opentelemetry` | `Runtime (requirements.lock)` | `1.46.1` | `Apache-2.0` | `fastapi` | Copyright OpenTelemetry Authors — https://github.com/open-telemetry/opentelemetry-python |
| `pycparser` | `pycparser` | `Runtime (requirements.lock)` | `3.12` | `BSD-3-Clause` | `cffi` | Copyright (c) 2008–2027 Eli Bendersky — https://github.com/eliben/pycparser |
| `pydantic_core` | `pydantic_core` | `Runtime (requirements.lock)` | `2.50.5` | `MIT` | `pydantic` | Copyright (c) 2022 Samuel Colvin and contributors — https://github.com/pydantic/pydantic/tree/main/pydantic-core |
| `python-dateutil` | `dateutil` | `Runtime (requirements.lock)` | `4.0.0` | `BSD-3-Clause` | `pandas` | Copyright 2017– Paul Ganssle & contributors; 2003–2011 Gustavo Niemeyer — https://github.com/dateutil/dateutil |
| `starlette` | `starlette` | `Runtime (requirements.lock)` | `1.10.0` | `BSD-3-Clause` | `fastapi` *(also imported in `tests/test_origin_headers_polling_and_onboarding_ui.py`)* | Copyright © 2018 Encode OSS Ltd — https://github.com/Kludex/starlette |
| `typing-inspection` | `typing_inspection` | `Runtime (requirements.lock)` | `0.4.5` | `MIT` | `fastapi`, `pydantic` | Copyright (c) 2025–present Pydantic Services Inc. — https://github.com/pydantic/typing-inspection |
| `typing_extensions` | `typing_extensions` | `Runtime (requirements.lock)` | `4.16.0` | `PSF-2.0` | `anyio`, `fastapi`, `opentelemetry-api`, `pydantic`, `pydantic_core`, `typing-inspection` | Python Software Foundation / Guido van Rossum et al. — https://github.com/python/typing_extensions |
| `tzdata` | `tzdata` | `Runtime (requirements.lock)` | `2026.6` | `Apache-2.0` | `pandas`, `python-dateutil` | Copyright (c) 2020 Paul Ganssle (Google); Python Software Foundation — https://github.com/python/tzdata |
| `execnet` | `execnet` | `Dev / Test` | `2.1.2` | `MIT` | `pytest-xdist` | Holger Krekel and others — https://github.com/pytest-dev/execnet |
| `iniconfig` | `iniconfig` | `Dev / Test` | `2.3.1` | `MIT` | `pytest` | Copyright (c) 2010–2023 Holger Krekel and others — https://github.com/pytest-dev/iniconfig |
| `packaging` | `packaging` | `Dev / Test` | `26.4` | `Apache-2.0 OR BSD-2-Clause` | `pytest` | Copyright (c) Donald Stufft and contributors — https://github.com/pypa/packaging |
| `pluggy` | `pluggy` | `Dev / Test` | `1.7.0` | `MIT` | `pytest`, `pytest-cov` | Copyright (c) 2015 Holger Krekel — https://github.com/pytest-dev/pluggy |
| `pyflakes` | `pyflakes` | `Dev / Test` | `4.1.0` | `MIT` | `autoflake` | Copyright 2005–2011 Divmod, Inc.; 2013–2014 Florent Xicluna — https://github.com/PyCQA/pyflakes |
| `Pygments` | `pygments` | `Dev / Test` | `2.21.0` | `BSD-2-Clause` | `pytest` | Copyright (c) 2006–2022 Georg Brandl and authors — https://github.com/pygments/pygments |

---

## 5. Table 4 — Python Standard Library Modules Imported (`PSF-2.0`)

All `74` standard-library modules imported across `ebenezer/`, `scripts/`, and `tests/` ship with CPython (`>=3.12`) under the **Python Software Foundation License Version 2 (`PSF-2.0`)**:

| Category | Standard Library Modules Imported |
| :--- | :--- |
| **Language, Types & Introspection** | `__future__`, `array`, `ast`, `bisect`, `copy`, `ctypes`, `dataclasses`, `enum`, `functools`, `importlib`, `inspect`, `itertools`, `tokenize`, `traceback`, `types`, `typing`, `unicodedata`, `warnings` |
| **Math, Decimal & Dates** | `calendar`, `datetime`, `decimal`, `math`, `numbers`, `random`, `statistics`, `time`, `zoneinfo` |
| **Persistence, Formats & Compression** | `base64`, `csv`, `email`, `gzip`, `hashlib`, `hmac`, `html`, `io`, `json`, `plistlib`, `secrets`, `sqlite3`, `struct`, `tomllib`, `uuid`, `xml`, `zipfile`, `zlib` |
| **OS, Concurrency, Networking & CLI** | `argparse`, `asyncio`, `atexit`, `collections`, `concurrent`, `contextlib`, `errno`, `fcntl`, `http`, `ipaddress`, `logging`, `mimetypes`, `msvcrt`, `multiprocessing`, `os`, `pathlib`, `re`, `shlex`, `shutil`, `signal`, `socket`, `stat`, `subprocess`, `sys`, `tempfile`, `threading`, `unittest`, `urllib`, `webbrowser` |

---

## 6. Table 5 — Vendored Frontend Libraries, Build-Time Fonts & Third-Party Test Fixtures

Every third-party file vendored into `ebenezer/static/vendor/`, `scripts/brand/fonts/`, or `tests/fixtures/`:

| Repository Path | Component & Version | SPDX License | Copyright & Upstream Attribution | Purpose in Ebenezer Money |
| :--- | :--- | :--- | :--- | :--- |
| [`ebenezer/static/vendor/plotly.min.js`](../ebenezer/static/vendor/plotly.min.js) | `plotly.js` `2.27.0` | `MIT` | Copyright 2012–2023, Plotly, Inc. — https://github.com/plotly/plotly.js (`LICENSE`: MIT) | Self-hosted offline browser charting engine rendered by `ebenezer/static/js/*.js` with zero external CDN requests |
| [`scripts/brand/fonts/Roboto-Medium.ttf`](../scripts/brand/fonts/Roboto-Medium.ttf) | `Roboto` `2.138` Medium (unhinted TTF, `name` ID 5 `Version 2.138`) | `Apache-2.0` | Copyright 2011 Google Inc. All Rights Reserved. — https://github.com/googlefonts/roboto/releases (release `2.138`, asset `roboto-unhinted.zip`; license text in [`scripts/brand/fonts/LICENSE`](../scripts/brand/fonts/LICENSE)) | Build-time only: `scripts/build_brand_assets.py` converts the `Wealth` wordmark and brand-sheet labels into vector outlines; never shipped as a web font or loaded by the browser |
| [`scripts/brand/fonts/Roboto-Bold.ttf`](../scripts/brand/fonts/Roboto-Bold.ttf) | `Roboto` `2.138` Bold (unhinted TTF, `name` ID 5 `Version 2.138`) | `Apache-2.0` | Copyright 2011 Google Inc. All Rights Reserved. — https://github.com/googlefonts/roboto/releases (release `2.138`, asset `roboto-unhinted.zip`; license text in [`scripts/brand/fonts/LICENSE`](../scripts/brand/fonts/LICENSE)) | Build-time only: outlines for the `Cone` half of the wordmark; never shipped as a web font or loaded by the browser |
| [`scripts/brand/fonts/LICENSE`](../scripts/brand/fonts/LICENSE) | Apache License, Version 2.0 (verbatim text bundled in the Roboto `2.138` release) | `Apache-2.0` | Apache Software Foundation license text distributed with Roboto by Google Inc. | Retains the upstream license notice next to the vendored font files (Apache-2.0 §4) |
| [`tests/fixtures/ofx/THIRD_PARTY_LICENSES.md`](../tests/fixtures/ofx/THIRD_PARTY_LICENSES.md) (`10` `.ofx`/`.qfx` files in `tests/fixtures/ofx/`) | `jseutter/ofxparse`, `asgrim/ofxparser`, `bradenmacdonald/ofx-js`, `Fabiopf02/ofx-data-extractor` | `MIT` | Copyright 2009 Jerry Seutter; 2017 James Titcumb; 2012–2017 Apps Attic Ltd.; 2023 Fábio Pereira França (full per-file source URLs & MIT license texts in [`tests/fixtures/ofx/THIRD_PARTY_LICENSES.md`](../tests/fixtures/ofx/THIRD_PARTY_LICENSES.md)) | Read-only OFX SGML/XML and Quicken `.qfx` statement parser test corpus (excluded from runtime builds) |
