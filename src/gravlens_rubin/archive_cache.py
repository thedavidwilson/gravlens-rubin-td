# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Local disk cache for astronomy archive queries and Zstd Parquet staging.

Avoids repeating slow TAP/ADQL, MAST, or JPL Horizons network queries during
development and enables deterministic offline regression tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

try:
    from datetime import UTC
except ImportError:  # Python 3.10 fallback
    UTC = timezone.utc  # noqa: UP017

T = TypeVar("T")


def shared_catalog_path(filename: str) -> Path:
    """Resolve a path inside the shared multi-project Parquet catalog store."""
    base = os.getenv("ASTRO_SHARED_CATALOGS")
    root = (
        Path(base)
        if base
        else Path.home() / ".gemini" / "antigravity" / "scratch" / ".shared_catalogs"
    )
    root.mkdir(parents=True, exist_ok=True)
    return root / filename


class ArchiveQueryCache:
    """SQLite-backed JSON cache for remote archive metadata & ephemeris lookups."""

    def __init__(
        self, db_path: Path | str = Path("data/cache/archive_cache.sqlite")
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS archive_queries (
                    query_key TEXT PRIMARY KEY,
                    service TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30.0)

    @staticmethod
    def make_key(service: str, params: Any) -> str:
        canonical = json.dumps(
            {"service": service, "params": params}, sort_keys=True, default=repr
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get_or_fetch(
        self,
        service: str,
        params: Any,
        fetcher: Callable[[], T],
        *,
        force_refresh: bool = False,
    ) -> Any:
        key = self.make_key(service, params)
        if not force_refresh:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload_json FROM archive_queries WHERE query_key = ?",
                    (key,),
                ).fetchone()
                if row is not None:
                    conn.execute(
                        "UPDATE archive_queries SET hits = hits + 1 WHERE query_key = ?",
                        (key,),
                    )
                    return json.loads(row[0])

        result = fetcher()
        now = datetime.now(UTC).isoformat()
        encoded = json.dumps(result, default=str)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO archive_queries
                    (query_key, service, payload_json, created_at, hits)
                VALUES (?, ?, ?, ?, 0)
                """,
                (key, service, encoded, now),
            )
        return result


def save_parquet_zstd(df: Any, path: Path | str) -> Path:
    """Write a Polars or Pandas DataFrame to Zstd-compressed Parquet."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(df, "write_parquet"):
        df.write_parquet(out, compression="zstd")
    elif hasattr(df, "to_parquet"):
        df.to_parquet(out, compression="zstd", index=False)
    else:
        raise TypeError("Expected a Polars or Pandas DataFrame.")
    return out


def load_parquet(path: Path | str) -> Any:
    """Load a Parquet file using Polars when available, falling back to Pandas."""
    src = Path(path)
    try:
        import polars as pl

        return pl.read_parquet(src)
    except ImportError:
        import pandas as pd

        return pd.read_parquet(src)
