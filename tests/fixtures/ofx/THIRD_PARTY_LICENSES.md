# Third-Party MIT Licenses — OFX / QFX Test Fixture Corpus

I vendored the synthetic and sanitized `.ofx` and `.qfx` test fixtures in `tests/fixtures/ofx/` exclusively from MIT-licensed open-source repositories to verify Ebenezer Money's read-only statement parser across SGML v1.02, Quicken Web Connect (`.qfx` / `<INTU.BID>`), empty/unclosed SGML tags, European/Brazilian comma-decimal amounts, OFX v2.x XML (`<![CDATA[...]]>`), and brokerage/401(k) `<SECLIST>` CUSIP resolution.

> **Upstream License Verification Note**: During license verification, I confirmed that `csingley/ofxtools` is licensed under `GPL-3.0-only` (`https://github.com/csingley/ofxtools/blob/master/LICENSE` and `pyproject.toml`) rather than MIT. No files from `csingley/ofxtools` or any other copyleft repository are included in this directory.

---

## 1. File-by-File Source Attribution

| Local Fixture Filename | Upstream Repository | License | Upstream Source URL |
| :--- | :--- | :--- | :--- |
| `checking.ofx` | `jseutter/ofxparse` | MIT | https://raw.githubusercontent.com/jseutter/ofxparse/master/tests/fixtures/checking.ofx |
| `ofx-v102-empty-tags.ofx` | `jseutter/ofxparse` | MIT | https://raw.githubusercontent.com/jseutter/ofxparse/master/tests/fixtures/ofx-v102-empty-tags.ofx |
| `suncorp_xml200.ofx` | `jseutter/ofxparse` | MIT | https://raw.githubusercontent.com/jseutter/ofxparse/master/tests/fixtures/suncorp.ofx |
| `fidelity.ofx` | `jseutter/ofxparse` | MIT | https://raw.githubusercontent.com/jseutter/ofxparse/master/tests/fixtures/fidelity.ofx |
| `investment_401k.ofx` | `jseutter/ofxparse` | MIT | https://raw.githubusercontent.com/jseutter/ofxparse/master/tests/fixtures/investment_401k.ofx |
| `vanguard401k.ofx` | `jseutter/ofxparse` | MIT | https://raw.githubusercontent.com/jseutter/ofxparse/master/tests/fixtures/vanguard401k.ofx |
| `stmtrs_unclosed_empty.ofx` | `asgrim/ofxparser` | MIT | https://raw.githubusercontent.com/asgrim/ofxparser/master/tests/fixtures/ofxdata-selfclose.ofx |
| `invstmtrs_xml202.ofx` | `asgrim/ofxparser` | MIT | https://raw.githubusercontent.com/asgrim/ofxparser/master/tests/fixtures/ofxdata-investments-xml.ofx |
| `credit_card.qfx` | `bradenmacdonald/ofx-js` | MIT | https://raw.githubusercontent.com/bradenmacdonald/ofx-js/master/test/data/credit-card.qfx |
| `stmtrs_comma_decimal.ofx` | `Fabiopf02/ofx-data-extractor` | MIT | https://raw.githubusercontent.com/Fabiopf02/ofx-data-extractor/main/tests/example.ofx |

---

## 2. `jseutter/ofxparse` — MIT License

Source: https://github.com/jseutter/ofxparse/blob/master/LICENSE

```text
Copyright (c) 2009 Jerry Seutter

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.
```

---

## 3. `asgrim/ofxparser` — MIT License

Source: https://github.com/asgrim/ofxparser/blob/master/LICENSE

```text
Copyright (c) 2017 James Titcumb

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 4. `bradenmacdonald/ofx-js` — MIT License

Source: https://github.com/bradenmacdonald/ofx-js/blob/master/LICENSE

```text
The MIT License

Copyright 2012-2017 Apps Attic Ltd.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 5. `Fabiopf02/ofx-data-extractor` — MIT License

Source: https://github.com/Fabiopf02/ofx-data-extractor/blob/main/LICENSE

```text
MIT License

Copyright (c) 2023 Fábio Pereira França

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
