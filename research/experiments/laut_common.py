"""Shared paths and the LLM factory for the workshop experiments.

The scripts here reuse the `jsonparse` module of an earlier project (vendor/jsonparse) and the LLM client
of an earlier project (vendor/llmclient). They keep their own logs and
their own response cache, so earlier data stay untouched. Run them with the packages of requirements.txt:

    cd "$VENDOR_REPO" && uv run --frozen python "<workshop>/experiments/<script>.py" ...
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
VENDOR = Path(os.environ.get(
    "VENDOR_REPO", Path(__file__).resolve().parents[1] / "vendor"))
VENDOR = Path(os.environ.get(
    "VENDOR_REPO", Path(__file__).resolve().parents[1] / "vendor"))
sys.path.insert(0, str(VENDOR))  # earlier packages
sys.path.insert(0, str(VENDOR / "experiments"))  # helpers of earlier scripts
sys.path.insert(0, str(VENDOR))  # llmclient.llm: the LLM client with the Adaption backend

RAW = WS / "results" / "raw"
SUM = WS / "results" / "summary"
CACHE = WS / "results" / "cache" / "llm_laut.sqlite"
SEATS = ["P1", "P2", "P3", "P4"]
PAIR = ("P1", "P3")
MODEL = "adaption/deepseek-v4-flash"


class _Paced:
    """httpx client for Adaption that starts at most `per_minute` requests a minute. The key is
    limited to 50 requests a minute, and without pacing most calls bounce and wait."""

    def __init__(self, per_minute: float):
        import httpx

        self._c = httpx.AsyncClient(timeout=180, limits=httpx.Limits(max_connections=256))
        self._gap = 60.0 / per_minute
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def post(self, *args, **kwargs):
        async with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self._gap
        if wait > 0:
            await asyncio.sleep(wait)
        return await self._c.post(*args, **kwargs)


def make_llm(cap_usd: float, pins: dict | None = None, max_concurrency: int | None = None,
             adaption_per_minute: float = 46.0):
    """LLM client whose budget cap counts only what the workshop experiments have spent.

    The stock client takes the larger of its ledger and the spend OpenRouter reports for the
    whole key, which includes the earlier projects. Here the ledger of the workshop cache is the
    only counter, so `cap_usd` is the total these experiments may ever spend, over OpenRouter
    and Adaption together.
    """
    from llmclient.llm import LLM  # superset of an earlier client: also serves "adaption/<id>"

    llm = LLM(budget_usd=cap_usd, cache_path=CACHE, provider_pins=pins,
              max_concurrency=max_concurrency)
    llm.key_usage = lambda: None  # ledger of this cache only
    llm._adaption_http = _Paced(adaption_per_minute)
    return llm


def spent() -> float:
    import sqlite3

    if not CACHE.exists():
        return 0.0
    db = sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True)
    try:
        return float(db.execute("SELECT COALESCE(SUM(cost), 0) FROM spend").fetchone()[0])
    finally:
        db.close()
