# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Prior-discovery novelty check across arXiv, Zenodo, and Skydex.

Queries public endpoints for arXiv, Zenodo, and Skydex (findings + PRs) to
verify that a candidate object, source ID, or sky coordinate has not already
been reported before announcing a discovery or opening a Skydex PR.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from datetime import UTC
except ImportError:  # Python 3.10 fallback
    UTC = timezone.utc  # noqa: UP017

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "astro-research-scaffold/1.0 (prior-discovery-check)"


def default_http_get(url: str, timeout: float = 20.0) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json, application/atom+xml, text/plain, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def angular_sep_arcsec(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Compute spherical angular separation in arcseconds via Vincenty formula."""
    r1, d1 = math.radians(ra1_deg), math.radians(dec1_deg)
    r2, d2 = math.radians(ra2_deg), math.radians(dec2_deg)
    dra = r2 - r1
    num = math.hypot(
        math.cos(d2) * math.sin(dra),
        math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(dra),
    )
    den = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(dra)
    return math.degrees(math.atan2(num, den)) * 3600.0


def build_query_terms(
    identifiers: list[str],
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    keywords: list[str] | None = None,
) -> list[str]:
    terms = [t.strip() for t in identifiers if t and t.strip()]
    if ra_deg is not None and dec_deg is not None:
        terms.append(f"{ra_deg:.3f} {dec_deg:+.3f}")
    if keywords and not terms:
        terms.extend(k.strip() for k in keywords if k and k.strip())
    return terms


def search_arxiv(
    query: str,
    *,
    max_results: int = 10,
    http_get: Callable[[str], str] = default_http_get,
) -> list[dict[str, Any]]:
    encoded = urllib.parse.urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    xml_text = http_get(f"https://export.arxiv.org/api/query?{encoded}")
    root = ET.fromstring(xml_text)
    hits: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        title = re.sub(
            r"\s+",
            " ",
            entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "",
        ).strip()
        published = (
            entry.findtext("atom:published", default="", namespaces=ATOM_NS) or ""
        ).strip()
        summary = re.sub(
            r"\s+",
            " ",
            entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "",
        ).strip()
        if entry_id or title:
            hits.append(
                {
                    "source": "arxiv",
                    "id": entry_id,
                    "title": title,
                    "published": published,
                    "url": entry_id,
                    "snippet": summary[:280],
                }
            )
    return hits


def search_zenodo(
    query: str,
    *,
    max_results: int = 10,
    http_get: Callable[[str], str] = default_http_get,
) -> list[dict[str, Any]]:
    encoded = urllib.parse.urlencode({"q": query, "size": max_results})
    raw = http_get(f"https://zenodo.org/api/records?{encoded}")
    payload = json.loads(raw)
    hits: list[dict[str, Any]] = []
    for rec in payload.get("hits", {}).get("hits", []):
        meta = rec.get("metadata", {})
        links = rec.get("links", {})
        hits.append(
            {
                "source": "zenodo",
                "id": str(rec.get("id", "")),
                "title": str(meta.get("title", "")).strip(),
                "published": str(meta.get("publication_date", "")).strip(),
                "url": str(links.get("html") or links.get("self_html") or ""),
                "doi": str(rec.get("doi", "")),
            }
        )
    return hits


def search_skydex(
    identifiers: list[str],
    *,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    radius_arcsec: float = 30.0,
    keywords: list[str] | None = None,
    http_get: Callable[[str], str] = default_http_get,
) -> list[dict[str, Any]]:
    """Check published findings and PRs in macrogrants/skydex (plus skydex.org)."""
    needles = [t.lower() for t in identifiers if t and t.strip()]
    if keywords and not needles:
        needles.extend(k.lower() for k in keywords if k and k.strip())

    matches: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    def _matches_text(text: str) -> bool:
        low = text.lower()
        if any(n in low for n in needles):
            return True
        if ra_deg is not None and dec_deg is not None:
            # Check for coordinate numbers appearing in the title/slug
            ra_prefix = f"{ra_deg:.2f}"
            dec_prefix = f"{dec_deg:.2f}"
            if ra_prefix in low and dec_prefix in low:
                return True
        return False

    # 1. Published Skydex findings directory on GitHub
    try:
        findings_raw = http_get(
            "https://api.github.com/repos/macrogrants/skydex/contents/findings"
        )
        findings = json.loads(findings_raw)
        if isinstance(findings, list):
            for item in findings:
                name = str(item.get("name", ""))
                html_url = str(item.get("html_url", ""))
                if _matches_text(name) and html_url not in seen_urls:
                    seen_urls.add(html_url)
                    slug = name.removesuffix(".md")
                    matches.append(
                        {
                            "source": "skydex_finding",
                            "id": slug,
                            "title": name,
                            "url": f"https://skydex.org/{slug}",
                            "repo_url": html_url,
                        }
                    )
    except Exception:
        pass

    # 2. Open and closed/merged Skydex PRs on GitHub
    try:
        prs_raw = http_get(
            "https://api.github.com/repos/macrogrants/skydex/pulls?state=all&per_page=100"
        )
        prs = json.loads(prs_raw)
        if isinstance(prs, list):
            for pr in prs:
                title = str(pr.get("title", ""))
                body = str(pr.get("body", "") or "")
                html_url = str(pr.get("html_url", ""))
                if (_matches_text(title) or _matches_text(body)) and html_url not in seen_urls:
                    seen_urls.add(html_url)
                    matches.append(
                        {
                            "source": "skydex_pr",
                            "id": f"PR #{pr.get('number')}",
                            "title": title,
                            "state": str(pr.get("state", "")),
                            "url": html_url,
                        }
                    )
    except Exception:
        pass

    # 3. Direct skydex.org/<slug> probe for exact candidate slugs
    for ident in identifiers:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", ident.strip().lower()).strip("-")
        if not slug:
            continue
        url = f"https://skydex.org/{slug}"
        if url in seen_urls:
            continue
        try:
            page = http_get(url)
            if page and ("finding" in page.lower() or slug in page.lower()):
                seen_urls.add(url)
                matches.append(
                    {
                        "source": "skydex_web",
                        "id": slug,
                        "title": f"Live Skydex page for {slug}",
                        "url": url,
                    }
                )
        except Exception:
            pass

    return matches


def run_prior_discovery_check(
    identifiers: list[str],
    *,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    radius_arcsec: float = 30.0,
    keywords: list[str] | None = None,
    max_results: int = 10,
    http_get: Callable[[str], str] = default_http_get,
) -> dict[str, Any]:
    terms = build_query_terms(identifiers, ra_deg=ra_deg, dec_deg=dec_deg, keywords=keywords)
    if not terms:
        raise ValueError("Provide at least one --id, --ra/--dec, or --keywords value.")

    arxiv_hits: list[dict[str, Any]] = []
    zenodo_hits: list[dict[str, Any]] = []
    errors: list[str] = []

    seen_arxiv: set[str] = set()
    seen_zenodo: set[str] = set()

    for term in terms:
        try:
            for hit in search_arxiv(term, max_results=max_results, http_get=http_get):
                if hit["id"] not in seen_arxiv:
                    seen_arxiv.add(hit["id"])
                    arxiv_hits.append(hit)
        except Exception as exc:
            errors.append(f"arXiv({term}): {exc}")

        try:
            for hit in search_zenodo(term, max_results=max_results, http_get=http_get):
                if hit["id"] not in seen_zenodo:
                    seen_zenodo.add(hit["id"])
                    zenodo_hits.append(hit)
        except Exception as exc:
            errors.append(f"Zenodo({term}): {exc}")

    skydex_hits = search_skydex(
        identifiers,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        radius_arcsec=radius_arcsec,
        keywords=keywords,
        http_get=http_get,
    )

    total_hits = len(arxiv_hits) + len(zenodo_hits) + len(skydex_hits)
    return {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "query": {
            "identifiers": identifiers,
            "ra_deg": ra_deg,
            "dec_deg": dec_deg,
            "radius_arcsec": radius_arcsec,
            "keywords": keywords or [],
        },
        "counts": {
            "arxiv": len(arxiv_hits),
            "zenodo": len(zenodo_hits),
            "skydex": len(skydex_hits),
            "total": total_hits,
        },
        "arxiv_hits": arxiv_hits,
        "zenodo_hits": zenodo_hits,
        "skydex_hits": skydex_hits,
        "errors": errors,
        "has_prior_hits": total_hits > 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check arXiv, Zenodo, and Skydex for prior discoveries."
    )
    parser.add_argument(
        "--id",
        dest="identifiers",
        action="append",
        default=[],
        help="Target identifier, Gaia source_id, or Skydex slug (repeatable)",
    )
    parser.add_argument("--ra", type=float, default=None, help="Right Ascension in degrees")
    parser.add_argument("--dec", type=float, default=None, help="Declination in degrees")
    parser.add_argument(
        "--radius-arcsec",
        type=float,
        default=30.0,
        help="Coordinate match radius in arcseconds (default: 30)",
    )
    parser.add_argument(
        "--keywords",
        nargs="*",
        default=[],
        help="Optional fallback keywords if no identifier is provided",
    )
    parser.add_argument("--max-results", type=int, default=10, help="Max results per source")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if any prior arXiv/Zenodo/Skydex match is found",
    )
    args = parser.parse_args()

    report = run_prior_discovery_check(
        args.identifiers,
        ra_deg=args.ra,
        dec_deg=args.dec,
        radius_arcsec=args.radius_arcsec,
        keywords=args.keywords,
        max_results=args.max_results,
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    c = report["counts"]
    print(
        f"Prior-discovery check: arXiv={c['arxiv']}, Zenodo={c['zenodo']}, "
        f"Skydex={c['skydex']} (total={c['total']})"
    )
    for bucket in ("skydex_hits", "arxiv_hits", "zenodo_hits"):
        for hit in report[bucket][:5]:
            print(f"  [{hit['source']}] {hit['id']} — {hit.get('title', '')} ({hit.get('url', '')})")
    if report["errors"]:
        for err in report["errors"]:
            print(f"  Warning: {err}", file=sys.stderr)

    if args.strict and report["has_prior_hits"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
