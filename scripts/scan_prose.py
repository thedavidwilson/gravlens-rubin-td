# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Lightweight scanner for common AI-sounding prose patterns in .tex/.md drafts."""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

FLAGGED_WORDS = [
    "delve",
    "underscore",
    "underscores",
    "underscoring",
    "tapestry",
    "pivotal",
    "intricate",
    "testament",
    "landscape",
    "paradigm",
    "realm",
    "interplay",
    "cornerstone",
    "showcase",
    "showcases",
    "groundbreaking",
    "unprecedented",
    "plethora",
    "myriad",
    "meticulous",
    "meticulously",
    "multifaceted",
    "seamless",
    "seamlessly",
    "revolutionize",
    "elucidate",
    "harness",
    "foster",
    "nuanced",
    "notably",
    "moreover",
    "furthermore",
]

FLAGGED_PHRASES = [
    r"\bnot only\b.{1,60}\bbut also\b",
    r"\bit is worth noting that\b",
    r"\bit should be noted that\b",
    r"\bin order to\b",
    r"\bdue to the fact that\b",
    r"\bpave(?:s|d)? the way\b",
    r"\bshed(?:s)? light on\b",
    r"\bplay(?:s)? a (?:crucial|pivotal|key|vital) role\b",
    r",\s+(?:thereby|thus)\s+\w+ing\b",
]


def strip_latex_noise(text: str) -> str:
    """Remove comments and inline math/commands to reduce false positives."""
    lines = []
    for line in text.splitlines():
        # Strip LaTeX comments (ignoring escaped \%)
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        lines.append(cleaned)
    joined = "\n".join(lines)
    joined = re.sub(r"\$\$.*?\$\$", " MATH ", joined, flags=re.DOTALL)
    joined = re.sub(r"\$[^$\n]+\$", " MATH ", joined)
    return joined


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan .tex/.md draft for AI prose tics.")
    parser.add_argument("path", type=Path, help="Path to .tex, .md, or .txt file")
    args = parser.parse_args()

    if not args.path.exists():
        print(f"File not found: {args.path}", file=sys.stderr)
        return 1

    raw = args.path.read_text(encoding="utf-8", errors="replace")
    word_re = re.compile(r"\b(" + "|".join(FLAGGED_WORDS) + r")\b", re.IGNORECASE)
    phrase_res = [re.compile(p, re.IGNORECASE) for p in FLAGGED_PHRASES]

    word_hits: list[tuple[int, str]] = []
    phrase_hits: list[tuple[int, str]] = []

    for lineno, line in enumerate(raw.splitlines(), start=1):
        clean_line = re.sub(r"(?<!\\)%.*$", "", line)
        for m in word_re.finditer(clean_line):
            word_hits.append((lineno, m.group(0)))
        for pre in phrase_res:
            for m in pre.finditer(clean_line):
                phrase_hits.append((lineno, m.group(0)))

    em_dashes = raw.count("—") + raw.count("---")
    body = strip_latex_noise(raw)
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", body)
        if len(s.split()) >= 4
    ]
    lengths = [len(s.split()) for s in sentences]

    print(f"=== Prose Audit: {args.path.name} ===")
    print(f"Flagged words:   {len(word_hits)}")
    for lineno, tok in word_hits[:30]:
        print(f"  L{lineno}: {tok}")
    if len(word_hits) > 30:
        print(f"  ... and {len(word_hits) - 30} more")

    print(f"Flagged phrases: {len(phrase_hits)}")
    for lineno, tok in phrase_hits[:20]:
        print(f"  L{lineno}: {tok}")

    print(f"Em-dashes (—/---): {em_dashes}")
    if len(lengths) >= 3:
        mean_len = statistics.mean(lengths)
        stdev_len = statistics.stdev(lengths)
        print(
            f"Sentences (>=4 words): {len(lengths)} | "
            f"mean={mean_len:.1f} words, stdev={stdev_len:.1f}"
        )
    else:
        print(f"Sentences (>=4 words): {len(lengths)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
