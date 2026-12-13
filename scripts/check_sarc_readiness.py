# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Pre-flight check for MPC submissions under the SARC (Singletons and Archival
Observations Committee) process.

Reads an ADES PSV (v2022) file and reports:
1. Which public archive each station code belongs to and who the SARC contact is
   (contact them BEFORE sending archival data to the MPC).
2. Whether any rows carry a provID/permID (known object: do not submit).
3. For Rubin (X05) files: format checks against the Rubin SARC guidance
   (obsSubID, band, decimals, TAI->UTC 'Z' timestamps, header fields) and the two
   linkage rules (>=3 nights with >=2 detections 1.2" apart; or TNO rule of >=8
   observations on >=6 nights within <30 nights).

This does NOT replace Rubin's official checker (`rubin-sarc-check`,
https://github.com/lsst-ssp/sarc-guidance) or Rubin's SARC submission site
(https://usdf-rsp-dev.slac.stanford.edu/verify-discovery/). Run those too.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from datetime import UTC
except ImportError:  # Python 3.10 fallback
    UTC = timezone.utc  # noqa: UP017

# Station code -> (archive, SARC contact). Source: MPC SARC documentation
# (docs.minorplanetcenter.net/mpc-ops-docs/data-and-services/sarc/). Re-check before use.
SARC_CONTACTS: dict[str, tuple[str, str]] = {
    "W84": ("DECam (NOIRLab)", "Tyler Linder"),
    "807": ("Cerro Tololo", "Tyler Linder"),
    "645": ("SDSS", "Tyler Linder"),
    "X05": ("Vera Rubin Observatory / LSST", "Rubin X05 SARC guidance (Mario Juric, mjuric@uw.edu)"),
    "C57": ("TESS", "SARC Chair"),
    "274": ("JWST", "SARC Chair"),
    "250": ("Hubble", "SARC Chair"),
    "273": ("Euclid", "SARC Chair"),
    "F51": ("Pan-STARRS", "Rob Weryk"),
    "F52": ("Pan-STARRS", "Rob Weryk"),
    "I41": ("ZTF", "Joe Masiero"),
    "C51": ("WISE/NEOWISE", "Joe Masiero"),
    "245": ("Spitzer", "Joe Masiero"),
    "C58": ("NEO Surveyor", "Joe Masiero"),
    "703": ("Catalina Sky Survey", "David Rankin"),
    "G96": ("Catalina Sky Survey", "David Rankin"),
    "G83": ("Catalina Sky Survey", "David Rankin"),
    "T05": ("ATLAS", "Larry Denneau"),
    "T08": ("ATLAS", "Larry Denneau"),
    "M22": ("ATLAS", "Larry Denneau"),
    "R17": ("ATLAS", "Larry Denneau"),
    "W68": ("ATLAS", "Larry Denneau"),
    "X11": ("VST", "Marco Micheli"),
    "I33": ("SOAR", "SARC Chair"),
    "T15": ("Gemini South", "SARC Chair"),
    "I11": ("Gemini North", "SARC Chair"),
}

RUBIN_PRODUCT_RE = re.compile(r"^LSST-(DP1-DS|DP1-S|DP2-DS|DP2-S|AP-DS|AP-S)-\d+$")
RUBIN_BANDS = {"Lu", "Lg", "Lr", "Li", "Lz", "Ly"}
FIRST_LAST_MIN_ARCSEC = 1.2


def parse_ades_psv(path: Path) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    """Return (header_blocks, rows) from an ADES PSV file."""
    header: dict[str, dict[str, str]] = {}
    rows: list[dict[str, str]] = []
    block = ""
    columns: list[str] | None = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        if line.startswith("#"):
            name = line[1:].strip()
            if name.startswith("version"):
                continue
            block = name
            header.setdefault(block, {})
            continue
        if line.startswith("!"):
            parts = line[1:].strip().split(None, 1)
            if parts:
                header.setdefault(block, {})[parts[0]] = parts[1] if len(parts) > 1 else ""
            continue
        cells = [c.strip() for c in line.split("|")]
        if columns is None:
            columns = cells
            continue
        if len(cells) == len(columns):
            rows.append(dict(zip(columns, cells, strict=True)))
    return header, rows


def _parse_time(s: str) -> datetime | None:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


def _mjd(dt: datetime) -> float:
    return (dt - datetime(1858, 11, 17, tzinfo=UTC)).total_seconds() / 86400.0


def _sep_arcsec(ra1: float, de1: float, ra2: float, de2: float) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, de1, ra2, de2))
    a = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(a)))) * 3600.0


def _decimals(s: str) -> int:
    return len(s.split(".", 1)[1]) if "." in s else 0


def analyze_tracklets(
    rows: list[dict[str, str]], night_boundary_utc_hour: float = 16.0
) -> dict[str, dict[str, Any]]:
    """Group rows by trkSub and compute Rubin-style linkage statistics."""
    groups: dict[str, list[tuple[float, float, float, int]]] = defaultdict(list)
    for r in rows:
        trk = r.get("trkSub") or r.get("provID") or r.get("permID") or "?"
        dt = _parse_time(r.get("obsTime", ""))
        try:
            ra, dec = float(r["ra"]), float(r["dec"])
        except (KeyError, ValueError):
            continue
        if dt is None:
            continue
        mjd = _mjd(dt)
        night = math.floor(mjd - night_boundary_utc_hour / 24.0)
        groups[trk].append((mjd, ra, dec, night))

    out: dict[str, dict[str, Any]] = {}
    for trk, obs in groups.items():
        obs.sort()
        by_night: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
        for mjd, ra, dec, night in obs:
            by_night[night].append((mjd, ra, dec))
        tracklet_nights = 0
        for pts in by_night.values():
            if len(pts) >= 2:
                sep = _sep_arcsec(pts[0][1], pts[0][2], pts[-1][1], pts[-1][2])
                if sep >= FIRST_LAST_MIN_ARCSEC:
                    tracklet_nights += 1
        nights = sorted(by_night)
        span_nights = (nights[-1] - nights[0]) if nights else 0
        out[trk] = {
            "n_obs": len(obs),
            "n_nights": len(nights),
            "n_valid_tracklet_nights": tracklet_nights,
            "span_nights": span_nights,
            "rule_general": tracklet_nights >= 3,
            "rule_tno": len(obs) >= 8 and len(nights) >= 6 and span_nights < 30,
            "single_night": len(nights) == 1,
        }
    return out


def check_file(path: Path, night_boundary_utc_hour: float = 16.0) -> dict[str, Any]:
    header, rows = parse_ades_psv(path)
    findings: list[dict[str, str]] = []

    def add(level: str, msg: str) -> None:
        findings.append({"level": level, "message": msg})

    stations = sorted({r.get("stn", "") for r in rows if r.get("stn")})
    if not stations:
        mpc = header.get("observatory", {}).get("mpcCode")
        stations = [mpc] if mpc else []
    contacts = {}
    for stn in stations:
        arch, who = SARC_CONTACTS.get(stn, ("not in checked list", "contact the MPC for guidance"))
        contacts[stn] = {"archive": arch, "sarc_contact": who}
        if stn in SARC_CONTACTS:
            add("ACTION", f"Station {stn} ({arch}) is a SARC archive: contact {who} BEFORE sending to the MPC.")
        else:
            add("INFO", f"Station {stn} not in the built-in SARC list; check the MPC SARC page.")

    known = [r for r in rows if r.get("provID") or r.get("permID")]
    if known:
        ids = sorted({r.get("permID") or r.get("provID") for r in known})
        add("BLOCK", f"{len(ids)} row-group(s) carry provID/permID (known objects): {', '.join(ids[:6])}. Do not submit known objects.")

    tracklets = analyze_tracklets(rows, night_boundary_utc_hour)
    for trk, t in tracklets.items():
        if t["single_night"]:
            add("WARN", f"{trk}: single-night arc ({t['n_obs']} obs). Singleton/single-night tracklets are exactly what SARC reviews; expect scrutiny.")

    if "X05" in stations:
        sub = header.get("submitter", {}).get("name", "")
        if not sub or re.search(r"automated|rubin lsst", sub, re.I):
            add("BLOCK", f"X05 header submitter name must be your own name/institution (found: '{sub}').")
        if "institution" not in header.get("submitter", {}):
            add("WARN", "X05 header submitter should include an institution.")
        if header.get("observers", {}).get("name", "") != "Vera C. Rubin Observatory":
            add("BLOCK", "X05 observers name must be 'Vera C. Rubin Observatory'.")
        for i, r in enumerate(rows, start=1):
            if not RUBIN_PRODUCT_RE.match(r.get("obsSubID", "")):
                add("BLOCK", f"row {i}: obsSubID must look like LSST-AP-DS-<id> (found '{r.get('obsSubID', '')}').")
                break
        for i, r in enumerate(rows, start=1):
            if r.get("band") not in RUBIN_BANDS:
                add("BLOCK", f"row {i}: band must be one of {sorted(RUBIN_BANDS)} (found '{r.get('band', '')}').")
                break
        for i, r in enumerate(rows, start=1):
            if _decimals(r.get("ra", "")) != 8 or _decimals(r.get("dec", "")) != 8:
                add("BLOCK", f"row {i}: ra/dec need exactly 8 decimals.")
                break
        for i, r in enumerate(rows, start=1):
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", r.get("obsTime", "")):
                add("BLOCK", f"row {i}: obsTime must be UTC to the millisecond with trailing Z (convert TAI->UTC, not TAI treated as UTC).")
                break
        for i, r in enumerate(rows, start=1):
            if r.get("astCat") != "Gaia3" or r.get("photCat") != "LSST2502":
                add("BLOCK", f"row {i}: X05 needs astCat=Gaia3 and photCat=LSST2502.")
                break
        for trk, t in tracklets.items():
            if t["rule_general"]:
                add("INFO", f"{trk}: meets general rule (>=3 nights with >=2 detections >=1.2\" apart). With exactly 3 tracklets you also need 2 supporting nights.")
            elif t["rule_tno"]:
                add("INFO", f"{trk}: meets TNO rule (>=8 obs on >=6 nights within <30 nights).")
            else:
                add("BLOCK", f"{trk}: meets neither Rubin linkage rule (nights={t['n_nights']}, valid tracklet nights={t['n_valid_tracklet_nights']}, obs={t['n_obs']}).")
        add("ACTION", "Run Rubin's official checker (rubin-sarc-check) and the SARC submission site; alert-stream (AP-*) non-urgent linkages are on hold per Rubin guidance.")

    blocking = any(f["level"] == "BLOCK" for f in findings)
    status = "BLOCKED" if blocking else ("SARC_CONTACT_REQUIRED" if contacts else "REVIEW")
    return {
        "file": str(path),
        "n_rows": len(rows),
        "stations": contacts,
        "tracklets": tracklets,
        "findings": findings,
        "status": status,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SARC readiness pre-check for ADES PSV files.")
    ap.add_argument("psv", type=Path, nargs="+", help="ADES PSV file(s)")
    ap.add_argument("--night-boundary-utc-hour", type=float, default=16.0,
                    help="UTC hour separating observing nights (default 16 = Chilean local noon)")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any file is BLOCKED")
    args = ap.parse_args()

    reports = [check_file(p, args.night_boundary_utc_hour) for p in args.psv]
    for rep in reports:
        print(f"\n{rep['file']}: {rep['status']} ({rep['n_rows']} rows)")
        for f in rep["findings"]:
            print(f"  [{f['level']}] {f['message']}")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    if args.strict and any(r["status"] == "BLOCKED" for r in reports):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
