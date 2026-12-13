# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Deterministic catalog-to-documentation consistency checker.

Verifies:
1. All JSON/CSV files under data/ and results/ parse cleanly.
2. When real result artifacts exist, checks that README.md and docs/results.md
   do not leave stale "TBD" placeholders or unverified numeric drift against
   declared metric assertions (`<!-- sync-assert: file.json:key=value -->`).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

SYNC_ASSERT_RE = re.compile(
    r"<!--\s*sync-assert:\s*([^:\s]+):([^\s=]+)=([^\s>]+)\s*-->"
)


def _lookup_dotted(obj: Any, dotted_key: str) -> Any:
    cur = obj
    for part in dotted_key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            raise KeyError(dotted_key)
    return cur


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check catalog files and README/docs/results.md synchronization."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on TBD warnings or sync-assert mismatches",
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    errors: list[str] = []
    warnings: list[str] = []
    json_count = 0
    csv_count = 0

    for folder in ("data", "results"):
        d = repo / folder
        if not d.is_dir():
            continue
        for jp in sorted(d.glob("*.json")):
            json_count += 1
            try:
                json.loads(jp.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Invalid JSON {jp.relative_to(repo)}: {exc}")
        for cp in sorted(d.glob("*.csv")):
            csv_count += 1
            try:
                with cp.open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.reader(fh)
                    next(reader, None)
            except Exception as exc:
                errors.append(f"Invalid CSV {cp.relative_to(repo)}: {exc}")

    doc_paths = [
        p
        for p in (repo / "README.md", repo / "docs" / "results.md")
        if p.exists()
    ]
    for doc in doc_paths:
        text = doc.read_text(encoding="utf-8", errors="replace")
        rel = doc.relative_to(repo).as_posix()
        if (json_count + csv_count) > 0 and re.search(r"\*TBD\*|\bTBD\b", text):
            warnings.append(
                f"{rel} still contains 'TBD' even though {json_count} JSON and {csv_count} CSV file(s) exist."
            )
        for match in SYNC_ASSERT_RE.finditer(text):
            rel_data, key, expected = match.groups()
            data_path = repo / rel_data
            if not data_path.exists():
                errors.append(f"{rel}: sync-assert target missing: {rel_data}")
                continue
            try:
                payload = json.loads(data_path.read_text(encoding="utf-8"))
                actual = str(_lookup_dotted(payload, key))
                if actual != expected:
                    errors.append(
                        f"{rel}: sync-assert mismatch for {rel_data}:{key}: "
                        f"expected {expected!r}, found {actual!r}"
                    )
            except Exception as exc:
                errors.append(f"{rel}: sync-assert error for {rel_data}:{key}: {exc}")

    print(
        f"Checked {json_count} JSON and {csv_count} CSV catalog file(s) across data/ and results/."
    )
    for w in warnings:
        print(f"Warning: {w}")
    for e in errors:
        print(f"Error: {e}", file=sys.stderr)

    if errors or (args.strict and warnings):
        return 1
    print("Results sync check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
