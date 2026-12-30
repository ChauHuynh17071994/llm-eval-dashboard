"""On-disk response cache so re-running a suite does not pay twice for the same answer.

Entries are keyed by a hash of everything that can change a completion: the
provider, its params, the model, the rendered system and user prompt, the
sampling settings and the case (offline providers answer per case). Any edit
to a prompt, a model setting or a case therefore misses the cache.

The latency of the original call is stored with the completion, so p50/p95
reports and latency gates stay meaningful on cached runs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .providers import Completion, CompletionRequest

SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key           TEXT PRIMARY KEY,
    text          TEXT NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    latency_ms    REAL NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


@dataclass(frozen=True)
class CachedResponse:
    completion: Completion
    latency_ms: float


def cache_key(provider: str, params: Mapping[str, Any], request: CompletionRequest) -> str:
    """Stable sha256 over the provider and every request field that shapes the answer."""
    payload = {
        "provider": provider,
        "params": params,
        "model": request.model,
        "system": request.system,
        "prompt": request.prompt,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "case_id": request.case_id,
        "variables": request.variables,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ResponseCache:
    """SQLite-backed completion cache. Counts hits and misses for reporting."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn:
            conn.executescript(SCHEMA)
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> CachedResponse | None:
        with closing(sqlite3.connect(self.path)) as conn:
            row = conn.execute(
                "SELECT text, input_tokens, output_tokens, latency_ms FROM responses WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return CachedResponse(Completion(row[0], row[1], row[2]), row[3])

    def put(self, key: str, completion: Completion, latency_ms: float) -> None:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO responses "
                "(key, text, input_tokens, output_tokens, latency_ms) VALUES (?, ?, ?, ?, ?)",
                (
                    key,
                    completion.text,
                    completion.input_tokens,
                    completion.output_tokens,
                    latency_ms,
                ),
            )

    def __len__(self) -> int:
        with closing(sqlite3.connect(self.path)) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0])
