# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Pre-flight check for MPC archival submissions (effective 11 Dec 2026 policy).

As of December 11, 2026, the Minor Planet Center (MPC) no longer requires
Singletons and Archival Observations Committee (SARC) review. Instead, the MPC
only processes observations from publicly available archives if the submitter
has been verified directly by MPC staff, and prioritizes single submissions of
scientifically interesting or time-sensitive objects while automated validation
tools (`archcheck`) are being built.

Reads an ADES PSV (v2022) file and reports:
1. Which listed public archive each station code belongs to and the MPC
   direct-verification workflow (submit first for priority single objects, then
   contact MPC Helpdesk with submission_id; hold large batches / routine
   single-night tracklets and publish them to Skydex instead).
2. Whether any rows carry a provID/permID (known object: do not submit).
3. Tracklet / night-count checks (flagging single-night arcs and multi-object
   batches that MPC currently cannot manually review).
4. For Rubin (X05) files: format checks against Rubin guidance (obsSubID, band,
   decimals, TAI->UTC 'Z' timestamps, header fields) and the two linkage rules
   (>=3 nights with >=2 detections 1.2" apart; or TNO rule of >=8 observations
   on >=6 nights within <30 nights).

Docs:
- https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-to-submit-archival-observations/
- https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-archival-observations-are-validated/
- https://lsst-ssp.github.io/sarc-guidance/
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

# Station code -> archive name (MPC listed publicly available archives, Dec 2026).
# Source: https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-to-submit-archival-observations/
PUBLIC_ARCHIVES: dict[str, str] = {
    "W84": "DECam (NOIRLab)",
    "807": "Cerro Tololo",
    "645": "SDSS",
    "X05": "Vera C. Rubin Observatory / LSST",
    "289": "Nancy Grace Roman Space Telescope",
    "C57": "TESS",
    "274": "JWST",
    "250": "Hubble",
    "273": "Euclid",
    "258": "Gaia",
    "F51": "Pan-STARRS",
    "F52": "Pan-STARRS",
    "I41": "ZTF",
    "C51": "WISE/NEOWISE",
    "245": "Spitzer",
    "C58": "NEO Surveyor",
    "703": "Catalina Sky Survey",
    "G96": "Catalina Sky Survey",
    "G83": "Catalina Sky Survey",
    "I52": "Catalina Sky Survey",
    "V06": "Catalina Sky Survey",
    "V00": "Catalina Sky Survey",
    "T05": "ATLAS",
    "T08": "ATLAS",
    "M22": "ATLAS",
    "R17": "ATLAS",
    "W68": "ATLAS",
    "X11": "VLT Survey Telescope (VST)",
    "I33": "SOAR",
    "T15": "Gemini North",
    "I11": "Gemini South",
    "568": "Mauna Kea",
    "266": "New Horizons KBO Search (Subaru)",
    "267": "New Horizons KBO Search (CFHT)",
}

# Backwards-compatible alias retained for any downstream import.
SARC_CONTACTS: dict[str, tuple[str, str]] = {
    stn: (arch, "MPC Staff Direct Verification (SARC no longer required as of 11 Dec 2026)")
    for stn, arch in PUBLIC_ARCHIVES.items()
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
        return datetime.fromisoformat(s).astimezone(UTC)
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
    """Group rows by trkSub and compute multi-night linkage statistics."""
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
    archives = {}
    for stn in stations:
        arch = PUBLIC_ARCHIVES.get(stn, "not in built-in archive list")
        archives[stn] = {
            "archive": arch,
            "verification": "MPC staff direct verification (effective 11 Dec 2026; SARC review no longer required)",
        }
        if stn in PUBLIC_ARCHIVES:
            add(
                "ACTION",
                f"Station {stn} ({arch}) is a public archive: MPC requires direct submitter verification "
                "(SARC review is no longer required). Submit only single high-interest/time-sensitive objects "
                "with UTC mid-exposure times, then contact MPC Helpdesk with submission_id.",
            )
        else:
            add("INFO", f"Station {stn} not in built-in public archive list; verify against MPC archival docs.")

    known = [r for r in rows if r.get("provID") or r.get("permID")]
    if known:
        ids = sorted({r.get("permID") or r.get("provID") for r in known})
        add("BLOCK", f"{len(ids)} row-group(s) carry provID/permID (known objects): {', '.join(ids[:6])}. Do not submit known objects.")

    tracklets = analyze_tracklets(rows, night_boundary_utc_hour)
    if len(tracklets) > 1:
        add(
            "WARN",
            f"File contains {len(tracklets)} objects/tracklets. MPC cannot currently review large archival batches; "
            "prioritize single scientifically interesting objects for MPC and publish batches to Skydex.",
        )
    for trk, t in tracklets.items():
        if t["single_night"]:
            add(
                "WARN",
                f"{trk}: single-night arc ({t['n_obs']} obs). Routine single-night archival tracklets are low priority "
                "at MPC (publish to Skydex; hold MPC Helpdesk inquiry until linked across multiple nights).",
            )

    if "X05" in stations:
        sub = header.get("submitter", {}).get("name", "")
        if not sub or re.search(r"automated|rubin lsst", sub, re.IGNORECASE):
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
        dp2_rows = [r for r in rows if r.get("obsSubID", "").startswith("LSST-DP2-")]
        if dp2_rows:
            add(
                "ACTION",
                f"Detected {len(dp2_rows)} proprietary Rubin DP2 row(s) (LSST-DP2-*). Per Rubin's 17 Dec 2026 policy, "
                "publicly sharing DP2 Solar System catalog/ADES measurements (Skydex, GitHub, Zenodo) is permitted ONLY "
                "after passing https://usdf-rsp-dev.slac.stanford.edu/verify-discovery/ (rubin-sarc-check --sign), and "
                "approval covers catalog data only—NEVER publicly share proprietary DP2 images/cutouts.",
            )
        add("ACTION", "Run rubin-sarc-check locally (and --sign with user approval for X-ADES-SIG:v1); non-urgent AP-* alert-stream linkages are on hold.")

    blocking = any(f["level"] == "BLOCK" for f in findings)
    status = "BLOCKED" if blocking else ("MPC_VERIFICATION_REQUIRED" if archives else "REVIEW")
    return {
        "file": str(path),
        "n_rows": len(rows),
        "stations": archives,
        "tracklets": tracklets,
        "findings": findings,
        "status": status,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="MPC archival submission readiness pre-check for ADES PSV files.")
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
