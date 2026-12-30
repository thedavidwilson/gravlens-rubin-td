# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Validate local Skydex finding drafts for required frontmatter constraints.

Enforces Skydex CI requirements before opening a PR:
- `short_description` must be present, non-empty, and strictly <= 120 characters
  (plain-English one-liner; Skydex rejects longer descriptions in CI).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MAX_SHORT_DESC_CHARS = 120
EXCLUDED_DIRS = frozenset({".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache"})
FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
SHORT_DESC_RE = re.compile(r"^short_description:\s*(.*)$", re.MULTILINE)
CLAIM_TYPE_RE = re.compile(r"^claim_type:\s*.+$", re.MULTILINE)
ID_RE = re.compile(r"^id:\s*.+$", re.MULTILINE)
DP2_REF_RE = re.compile(r"\bLSST-DP2-|\bRubin\s+DP2\b", re.IGNORECASE)
LOCAL_IMAGE_RE = re.compile(r"^\s*(?:cutout|src):\s*\S+\.(?:webp|png|jpe?g|fits)\b", re.MULTILINE | re.IGNORECASE)


def _strip_yaml_quotes(value: str) -> str:
    val = value.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        val = val[1:-1]
    return val.strip()


def find_skydex_drafts(repo: Path) -> list[Path]:
    drafts: list[Path] = []
    for path in sorted(repo.rglob("*.md")):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if path.name.startswith("_"):
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        m = FRONTMATTER_RE.match(text)
        if not m:
            continue
        fm = m.group(1)
        is_skydex = bool(
            SHORT_DESC_RE.search(fm)
            or (CLAIM_TYPE_RE.search(fm) and ID_RE.search(fm))
            or any(p.lower() in {"skydex_draft", "skydex_drafts", "findings"} for p in path.parts)
        )
        if is_skydex:
            drafts.append(path)
    return drafts


def check_repo(repo: Path, max_chars: int = MAX_SHORT_DESC_CHARS) -> tuple[int, list[str]]:
    drafts = find_skydex_drafts(repo)
    errors: list[str] = []
    for path in drafts:
        rel = path.relative_to(repo)
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        m = FRONTMATTER_RE.match(text)
        if not m:
            errors.append(f"{rel}: missing YAML frontmatter")
            continue
        fm = m.group(1)
        sd_match = SHORT_DESC_RE.search(fm)
        if not sd_match:
            errors.append(f"{rel}: missing `short_description` (required, <= {max_chars} chars)")
            continue
        val = _strip_yaml_quotes(sd_match.group(1))
        if not val:
            errors.append(f"{rel}: empty `short_description` (required, <= {max_chars} chars)")
            continue
        if len(val) > max_chars:
            errors.append(
                f"{rel}: `short_description` is {len(val)} chars (limit <= {max_chars}): {val!r}"
            )
        if DP2_REF_RE.search(text) and LOCAL_IMAGE_RE.search(fm):
            errors.append(
                f"{rel}: references Rubin DP2 AND attaches local image cutout(s). "
                "Per Rubin's 17 Dec 2026 policy, verify-discovery approval covers DP2 catalog/ADES data ONLY—never "
                "publicly upload proprietary DP2 image cutouts (use viewer: solar-orbit / public archival cutouts instead)."
            )
    return len(drafts), errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate local Skydex finding drafts.")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root directory")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=MAX_SHORT_DESC_CHARS,
        help=f"Maximum characters for short_description (default: {MAX_SHORT_DESC_CHARS})",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    n_drafts, errors = check_repo(repo, max_chars=args.max_chars)
    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print(f"Skydex drafts check: OK ({n_drafts} draft(s) checked, all short_description <= {args.max_chars} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
