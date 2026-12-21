#!/usr/bin/env python3
"""
Deterministic generator for Ebenezer Money Workstream 1 golden register snapshots
(`tests/fixtures/golden/*.register.json` + `t3_network_and_proxy_outcomes.json`)
and characterization pair artifacts (`tests/fixtures/characterization/*.json`).

Tests NEVER write into `tests/fixtures/`; only this developer script writes fixture outputs.

Usage:
    .venv/bin/python scripts/build_golden_register_snapshots.py
    .venv/bin/python scripts/build_golden_register_snapshots.py --target golden
    .venv/bin/python scripts/build_golden_register_snapshots.py --target characterization
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._golden_harness import (  # noqa: E402
    GOLDEN_DIR,
    load_all_register_scenario_specs,
    run_register_scenario,
    run_t3_outcomes_suite,
)


def build_golden_snapshots(output_dir: Path = GOLDEN_DIR) -> List[Path]:
    """Generates all `.register.json` files and `t3_network_and_proxy_outcomes.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    specs = load_all_register_scenario_specs()

    with tempfile.TemporaryDirectory(prefix="wc_golden_build_") as tmp:
        tmp_root = Path(tmp)
        for suite_kind, scenario_id, fixture_dir, spec in specs:
            snap = run_register_scenario(
                suite_kind,
                scenario_id,
                fixture_dir,
                spec,
                tmp_root / f"{suite_kind}_{scenario_id}",
            )
            dest = output_dir / f"{scenario_id}.register.json"
            dest.write_text(
                json.dumps(snap, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            written.append(dest)

        t3_snap = run_t3_outcomes_suite(tmp_root / "t3_outcomes")
        t3_dest = output_dir / "t3_network_and_proxy_outcomes.json"
        t3_dest.write_text(
            json.dumps(t3_snap, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(t3_dest)

    return written


def build_characterization_snapshots(only_pair: str = "all") -> List[Path]:
    """Generates characterization pair JSON files if `tests._characterization_harness` exists."""
    char_mod_path = REPO_ROOT / "tests" / "_characterization_harness.py"
    if not char_mod_path.is_file():
        return []
    from tests._characterization_harness import write_all_characterization_pairs

    return write_all_characterization_pairs(only_pair=only_pair)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic golden register snapshots and characterization fixtures."
    )
    parser.add_argument(
        "--target",
        choices=("all", "golden", "characterization"),
        default="all",
        help="Subset of fixtures to regenerate (default: all).",
    )
    parser.add_argument(
        "--pair",
        choices=("all", "pair1", "pair2", "pair3", "pair4", "pair5"),
        default="all",
        help="Optional single characterization pair to regenerate when --target is characterization/all.",
    )
    ns = parser.parse_args(argv)

    written: List[Path] = []
    if ns.target in ("all", "golden"):
        written.extend(build_golden_snapshots())
    if ns.target in ("all", "characterization"):
        written.extend(build_characterization_snapshots(only_pair=ns.pair))

    for p in written:
        print(f"Wrote {p.relative_to(REPO_ROOT).as_posix()}")
    print(f"Done ({len(written)} fixture file(s) generated).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
