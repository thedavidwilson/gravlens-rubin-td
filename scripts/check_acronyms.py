# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Deterministic docs quality check: acronym table coverage & style guardrails.

Checks:
1. Every acronym appearing in README.md, docs/*.md, and paper/*.{md,tex} is listed
   in docs/acronyms.md.
2. docs/acronyms.md entries are sorted alphabetically.
3. No documentation or manuscript contains forbidden hardware-framing phrases.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

# Common non-astronomy / markdown / roman-numeral tokens excluded from acronym warnings
IGNORE_TOKENS = frozenset(
    {
        "AC",
        "AD",
        "AGENTS",
        "AI",
        "AL",
        "AND",
        "API",
        "APPROACH",
        "AS",
        "AVG",
        "BLIND",
        "BY",
        "CANDIDATE",
        "CAST",
        "CC",
        "CI",
        "CITATION",
        "CLI",
        "COALESCE",
        "COUNT",
        "CPU",
        "CSV",
        "DD",
        "DEMOTED",
        "DISCOVERY",
        "DOI",
        "END",
        "ENV",
        "FAIL",
        "FAQ",
        "FIG",
        "FLOAT64",
        "FROM",
        "GB",
        "GPU",
        "GROUP",
        "HE",
        "HH",
        "HTML",
        "HTTP",
        "HTTPS",
        "ID",
        "IDS",
        "II",
        "III",
        "IV",
        "IX",
        "JOIN",
        "JSON",
        "KB",
        "LEAD",
        "LICENSE",
        "MB",
        "MD",
        "MINIMUM",
        "MIT",
        "MM",
        "NA",
        "NAN",
        "NEW",
        "NOTE",
        "OK",
        "ORDER",
        "OS",
        "OUT",
        "PASS",
        "PDF",
        "PLAN",
        "PNG",
        "PR",
        "README",
        "REJECT",
        "RESEARCH",
        "RESULTS",
        "RGB",
        "RULED",
        "SCIENCE",
        "SDK",
        "SELECT",
        "SNAP",
        "SQL",
        "SS",
        "STAR",
        "START",
        "SVG",
        "TB",
        "TBD",
        "THEORY",
        "TIP",
        "TODO",
        "TOP",
        "TPU",
        "TXT",
        "UI",
        "UNNEST",
        "UNSCORED",
        "URI",
        "URL",
        "UTF",
        "VI",
        "VII",
        "VIII",
        "WEBP",
        "WHERE",
        "XIX",
        "YAML",
        "YML",
    }
)

FORBIDDEN_PHRASES = (
    re.compile(r"\blaptop[-\s]scale\b", re.IGNORECASE),
    re.compile(r"\bon\s+(?:a|my|your|the|personal)\s+laptop\b", re.IGNORECASE),
    re.compile(r"\bpersonal\s+laptop\b", re.IGNORECASE),
)

ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`]+`")
DISPLAY_MATH_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
INLINE_MATH_RE = re.compile(r"\$[^$\n]+\$")
URL_RE = re.compile(r"https?://\S+")
DESIGNATION_OR_SECTOR_RE = re.compile(
    r"^(?:S\d{1,3}|[A-Z]{1,2}\d{1,4}|[A-Z]{3,4}\d{3,5}|F\d{3,4}[A-Z]?|J\d{4,6}|DR\d+|EDR\d*|BH\d+)$"
)


def strip_non_prose(text: str) -> str:
    text = CODE_FENCE_RE.sub(" ", text)
    text = INLINE_CODE_RE.sub(" ", text)
    text = DISPLAY_MATH_RE.sub(" ", text)
    text = INLINE_MATH_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    return text


def parse_defined_acronyms(acronyms_path: Path) -> tuple[list[str], set[str]]:
    if not acronyms_path.exists():
        return [], set()
    row_leads: list[str] = []
    all_tokens: set[str] = set()
    for line in acronyms_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if not cells:
            continue
        first = cells[0].strip("*` ")
        if not first or first.lower() == "acronym" or set(first) <= {"-", ":"}:
            continue
        row_leads.append(first)
        for part in re.split(r"\s*/\s*", first):
            part = part.strip("*` ")
            if part:
                all_tokens.add(part.upper())
    return row_leads, all_tokens


def collect_doc_files(repo: Path) -> list[Path]:
    files: list[Path] = []
    readme = repo / "README.md"
    if readme.exists():
        files.append(readme)
    for folder in ("docs", "paper"):
        d = repo / folder
        if d.is_dir():
            for ext in ("*.md", "*.tex"):
                for p in sorted(d.glob(ext)):
                    if p.name.lower() == "acronyms.md":
                        continue
                    files.append(p)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify docs/acronyms.md coverage and doc guardrails.")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root path")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any acronyms are missing from docs/acronyms.md",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    acronyms_path = repo / "docs" / "acronyms.md"
    defined_list, defined_upper = parse_defined_acronyms(acronyms_path)

    used: dict[str, set[str]] = {}
    style_violations: list[tuple[str, int, str]] = []

    for doc_path in collect_doc_files(repo):
        rel = doc_path.relative_to(repo).as_posix()
        raw = doc_path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(raw.splitlines(), start=1):
            for pat in FORBIDDEN_PHRASES:
                if pat.search(line):
                    style_violations.append((rel, lineno, line.strip()))
        cleaned = strip_non_prose(raw)
        for token in ACRONYM_RE.findall(cleaned):
            if (
                token in IGNORE_TOKENS
                or token.isdigit()
                or DESIGNATION_OR_SECTOR_RE.match(token)
            ):
                continue
            used.setdefault(token, set()).add(rel)

    missing = sorted(tok for tok in used if tok not in defined_upper)
    out_of_order = defined_list != sorted(defined_list, key=str.casefold)

    print(f"Scanned {len(collect_doc_files(repo))} doc/paper file(s); {len(defined_list)} acronym(s) defined.")
    if missing:
        print("Undocumented acronyms found:")
        for tok in missing:
            files_str = ", ".join(sorted(used[tok]))
            print(f"  - {tok} ({files_str})")
    else:
        print("Acronym coverage: OK")

    if out_of_order and defined_list:
        print("Warning: docs/acronyms.md is not sorted alphabetically.")

    if style_violations:
        print("Prohibited hardware-framing references found:")
        for rel, lineno, line in style_violations:
            print(f"  - {rel}:{lineno}: {line}")

    exit_code = 0
    if style_violations:
        exit_code = 1
    if args.strict and (missing or out_of_order):
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
