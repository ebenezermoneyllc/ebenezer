"""
Hermetic offline EOD market-data fixture loader for Ebenezer Money unit, GUI, and E2E tests.
"""

from __future__ import annotations

import functools
import gzip
import json
from pathlib import Path
from typing import Any, Dict

OFFLINE_EOD_FIXTURE_PATH: Path = (
    Path(__file__).resolve().parent / "fixtures" / "real_eod_prices.json.gz"
)


@functools.lru_cache(maxsize=1)
def load_offline_eod_fixture() -> Dict[str, Any]:
    """Loads and caches the deterministic offline EOD test fixture from `tests/fixtures/`."""
    if not OFFLINE_EOD_FIXTURE_PATH.is_file():
        raise FileNotFoundError(
            f"Offline EOD test fixture not found at {OFFLINE_EOD_FIXTURE_PATH}."
        )
    with gzip.open(OFFLINE_EOD_FIXTURE_PATH, "rt", encoding="utf-8") as gz_file:
        payload = json.load(gz_file)
    if not isinstance(payload, dict) or "tickers" not in payload:
        raise ValueError("Corrupt offline EOD test fixture structure.")
    return payload
