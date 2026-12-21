"""
Built-In Reports & Architecture Documentation Size, Link, Selector, Zero-LaTeX & Voice Gate.

Verifies:
  1. `docs/CUSTOM_REPORTS_SPEC.md` built-in reports contract and contributor testing guidance.
  2. `DESIGN.md`, `.agents/AGENTS.md`, and `.agents/skills/*/SKILL.md` size bounds,
     zero DOM ID/selector leaks, and relative/`file://` link resolution.
  3. Zero LaTeX and anti-AI voice compliance across reports and changelog docs.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

_DOM_ID_RE = re.compile(r"`#[a-z][a-z0-9]*-[a-z0-9-]+`")
_DATA_ATTR_RE = re.compile(r"\[data-[a-zA-Z0-9_-]+(?:\s*[~|^$*]?=\s*[^\]]+)?\](?!\()")
_MD_LINK_RE = re.compile(r"\]\(([^)]+)\)")
_LATEX_RE = re.compile(r"\\\(|\\\)|\\\[|\\\]|\$\$")
_BANNED_TERMS_RE = re.compile(
    r"\b(?:"
    r"delve|delves|delving|delved|"
    r"testament|landmark|decisively|robust|tapestry|beacon|paramount|holistic|multifaceted|"
    r"game-changer|whipsaw\s+drag|"
    r"demystify|demystifies|demystifying|demystified|"
    r"furthermore|moreover|ultimately|"
    r"crucially|notably|importantly|conversely|consequently|intriguingly|fundamentally|undeniably|"
    r"research-grade|deep-dive|deep\s+dive|simple\s+moving\s+average"
    r")\b",
    re.IGNORECASE,
)


def test_reports_spec_documents_builtin_architecture_and_mandatory_testing() -> None:
    spec_path = REPO_ROOT / "docs" / "CUSTOM_REPORTS_SPEC.md"
    assert spec_path.is_file()
    text = spec_path.read_text(encoding="utf-8")

    for tok in (
        "BUILTIN_REPORT_MODULES",
        "ReportDefinition",
        "report_configs",
        "capital_gains",
        "tmp_path",
        "pytest",
        "scripts/run_affected_tests.py",
    ):
        assert tok in text, f"docs/CUSTOM_REPORTS_SPEC.md missing {tok!r}"
    assert "ebenezer/custom/" not in text


def test_architecture_skills_design_changelog_and_links_synced() -> None:
    design_path = REPO_ROOT / "DESIGN.md"
    agents_path = REPO_ROOT / ".agents" / "AGENTS.md"
    arch_skill = REPO_ROOT / ".agents" / "skills" / "architecture_overview" / "SKILL.md"
    gui_skill = REPO_ROOT / ".agents" / "skills" / "gui_testing" / "SKILL.md"
    ops_skill = REPO_ROOT / ".agents" / "skills" / "operational_manual" / "SKILL.md"
    changelog = REPO_ROOT / "CHANGELOG.md"

    assert len(design_path.read_bytes()) <= 55_000
    assert len(agents_path.read_bytes()) <= 15_000

    for strict_doc in (design_path, arch_skill, gui_skill, ops_skill):
        doc_txt = strict_doc.read_text(encoding="utf-8")
        assert _DOM_ID_RE.findall(doc_txt) == [], f"DOM ID found in {strict_doc}"
        assert _DATA_ATTR_RE.findall(doc_txt) == [], f"data-attr selector found in {strict_doc}"

    checked_docs = (
        REPO_ROOT / "docs" / "CUSTOM_REPORTS_SPEC.md",
        REPO_ROOT / "docs" / "CSV_IMPORT_SPEC.md",
        REPO_ROOT / "docs" / "BACKUP_JSON_SPEC.md",
        changelog,
        design_path,
        arch_skill,
        gui_skill,
        ops_skill,
    )
    for doc in checked_docs:
        doc_txt = doc.read_text(encoding="utf-8")
        for m in _MD_LINK_RE.finditer(doc_txt):
            target = m.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0].strip()
            if not path_part:
                continue
            if path_part.startswith("file://"):
                cand = REPO_ROOT / path_part[len("file://") :]
            else:
                cand = (doc.parent / path_part).resolve()
            assert cand.is_relative_to(REPO_ROOT), f"Escaping link {target!r} in {doc}"
            assert cand.exists(), f"Broken link {target!r} -> {cand} in {doc}"


@pytest.mark.parametrize(
    "doc_relpath",
    [
        "docs/CUSTOM_REPORTS_SPEC.md",
        "CHANGELOG.md",
    ],
)
def test_reports_and_changelog_docs_free_of_ai_cliches_and_latex(doc_relpath: str) -> None:
    text = (REPO_ROOT / doc_relpath).read_text(encoding="utf-8")
    assert _LATEX_RE.findall(text) == [], f"LaTeX delimiter found in {doc_relpath}"
    assert _BANNED_TERMS_RE.findall(text) == [], f"Banned term found in {doc_relpath}"
