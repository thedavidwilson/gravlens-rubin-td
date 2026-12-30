"""Lightweight archival photographic plate variability check for bright lensed quasars.

Restricted strictly to bright (R < 20 or B < 17), resolved (separation >= 1.5")
strongly lensed quasar candidates so photographic plate resolution (~1.5"-3")
and limiting magnitudes are respected.

Combines:
1. Digitized Sky Survey (DSS / POSS-I / POSS-II / UKST) via ``astroquery.skyview``
2. Harvard DASCH DR7 historical light curves via ``daschlab``
3. Local SQLite query caching via :class:`gravlens_rubin.archive_cache.ArchiveQueryCache`
4. The Plate Timestamp & Filter Integrity Gate (per Color Blind Date++ and
   Skydex ``misdated-historical-images`` audits):
   - Empirical passband verification against Gaia DR3/DR4 field-star ``BP-RP``
     color slopes before comparing historical and modern magnitudes.
   - Survey-era timestamp validation and exclusion of plates with known
     POSS-I/II/UKST/DASCH timing, WCS, or defect flags.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from gravlens_rubin.archive_cache import ArchiveQueryCache

# Strict eligibility thresholds for digitized photographic plates.
MAX_R_MAG_FOR_PLATES: float = 20.0
MAX_B_MAG_FOR_PLATES: float = 17.0
MIN_SEPARATION_ARCSEC: float = 1.5

# Valid operational year ranges for photographic plate surveys.
# Plates outside these windows are flagged as misdated per historical-image audits.
SURVEY_VALID_YEAR_RANGES: dict[str, tuple[float, float]] = {
    "POSS-I": (1949.0, 1958.5),
    "POSS-II": (1985.0, 2002.5),
    "UKST": (1973.0, 2002.5),
    "SERC": (1973.0, 2002.5),
    "DSS1": (1949.0, 1988.0),
    "DSS2": (1985.0, 2002.5),
    "DASCH": (1885.0, 1992.5),
}

# Expected linear color-term ranges d(m_plate - G_Gaia) / d(BP - RP) for
# empirical passband verification (Color Blind Date++ style check).
BAND_COLOR_SLOPE_RANGES: dict[str, tuple[float, float]] = {
    "B": (0.35, 1.15),
    "R": (-0.45, 0.20),
    "I": (-1.05, -0.25),
}

# Known problematic plate IDs or header flags from historical-plate audits.
KNOWN_BAD_PLATE_FLAGS: frozenset[str] = frozenset(
    {
        "MISDATED",
        "CORRUPT_HEADER",
        "WCS_OFFSET",
        "COORD_ERROR",
        "TIMING_ERROR",
        "SATURATED",
        "PLATE_DEFECT",
        "TRAILED",
    }
)

# Minimum field-star calibration requirements for empirical passband verification.
MIN_CALIBRATION_STARS: int = 5
MIN_COLOR_BASELINE_MAG: float = 0.40
MAX_WCS_RMS_ARCSEC: float = 1.50
MAX_DATE_MJD_DISCREPANCY_DAYS: float = 1.0

# Historical AGN variability thresholds.
DEFAULT_PLATE_SYS_FLOOR_MAG: float = 0.15
MIN_DECADE_SHIFT_MAG: float = 0.40
MIN_DECADE_SIGNIFICANCE: float = 3.0
MIN_INTERNAL_REDUCED_CHI2: float = 3.0
MIN_INTERNAL_AMPLITUDE_MAG: float = 0.50


@dataclass(frozen=True)
class FieldStarCalibrator:
    """Gaia DR3/DR4 field star measured on a historical plate."""

    gaia_g_mag: float
    gaia_bp_rp: float
    plate_inst_mag: float
    plate_mag_err: float = 0.10


@dataclass(frozen=True)
class PlateObservation:
    """Single historical plate measurement before integrity gating."""

    plate_id: str
    survey: str  # e.g. "POSS-I", "POSS-II", "UKST", "DASCH"
    declared_band: str  # "B", "R", or "I"
    epoch_year: float
    mjd: float
    target_inst_mag: float
    target_mag_err: float
    calibrators: tuple[FieldStarCalibrator, ...] = ()
    wcs_rms_arcsec: float = 0.35
    header_flags: tuple[str, ...] = ()
    dasch_aflags: int = 0
    dasch_bflags: int = 0
    # Optional pre-verified color slope (used when DASCH catalog provides APASS/Gaia color terms)
    reported_color_slope: float | None = None


@dataclass(frozen=True)
class EligibilityResult:
    """Result of the bright & resolved plate-eligibility pre-filter."""

    eligible: bool
    dss_eligible: bool
    dasch_eligible: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlateGateVerdict:
    """Output of the Plate Timestamp & Filter Integrity Gate for one plate."""

    plate_id: str
    survey: str
    declared_band: str
    epoch_year: float
    passed: bool
    reasons: tuple[str, ...]
    empirical_color_slope: float | None = None
    inferred_band: str | None = None
    zero_point: float | None = None
    calibrated_mag: float | None = None
    calibrated_mag_err: float | None = None


@dataclass(frozen=True)
class HistoricalVariabilityReport:
    """Summary of multi-decade archival plate vs. modern ZTF/Rubin brightness."""

    target_name: str
    ra_deg: float
    dec_deg: float
    eligibility: EligibilityResult
    classification: str  # ACTIVE_QUASAR_CONFIRMED | STATIC_OR_LOW_AMP | INSUFFICIENT_VALID_PLATES | INELIGIBLE_SKIPPED
    historical_agn_variable: bool
    n_plates_total: int
    n_plates_passed: int
    n_plates_rejected: int
    baseline_years: float | None = None
    comparison_band: str | None = None
    historical_mag: float | None = None
    historical_mag_err: float | None = None
    modern_mag: float | None = None
    modern_mag_err: float | None = None
    delta_mag_decade: float | None = None
    delta_mag_significance: float | None = None
    internal_reduced_chi2: float | None = None
    internal_amplitude_mag: float | None = None
    verdicts: tuple[PlateGateVerdict, ...] = field(default_factory=tuple)


def _mjd_to_decimal_year(mjd: float) -> float:
    """Convert Modified Julian Date to approximate Julian decimal year."""
    return 2000.0 + (float(mjd) - 51544.5) / 365.25


def _normalize_band(band: str) -> str:
    """Map photographic emulsion/filter names to canonical B / R / I bands."""
    token = band.strip().upper()
    if token in {"B", "PG", "O", "J", "EJ", "BJ", "POSS-I O", "POSS-II J", "SERC-J", "DASCH_B"}:
        return "B"
    if token in {"R", "E", "F", "ER", "OR", "POSS-I E", "POSS-II F", "SERC-ER", "AAO-SES"}:
        return "R"
    if token in {"I", "N", "IV-N", "POSS-II N", "SERC-I"}:
        return "I"
    return token


def _normalize_survey(survey: str) -> str:
    """Normalize survey label to match SURVEY_VALID_YEAR_RANGES keys."""
    token = survey.strip().upper()
    for key in ("POSS-II", "POSS-I", "UKST", "SERC", "DSS2", "DSS1", "DASCH"):
        if key in token:
            return key
    if "POSS2" in token or "POSS 2" in token:
        return "POSS-II"
    if "POSS1" in token or "POSS 1" in token:
        return "POSS-I"
    return token


def check_plate_eligibility(
    *,
    separation_arcsec: float,
    r_mag: float | None = None,
    b_mag: float | None = None,
    min_separation_arcsec: float = MIN_SEPARATION_ARCSEC,
    max_r_mag: float = MAX_R_MAG_FOR_PLATES,
    max_b_mag: float = MAX_B_MAG_FOR_PLATES,
) -> EligibilityResult:
    """Restrict plate variability checks strictly to bright, >= 1.5\" candidates.

    Parameters
    ----------
    separation_arcsec:
        Angular separation between lensed quasar images in arcseconds.
    r_mag:
        Integrated modern R/r-band magnitude (AB or Vega); must be < 20 for DSS/POSS.
    b_mag:
        Integrated modern B/g-band magnitude; must be < 17 for DASCH DR7.
    """
    reasons: list[str] = []
    if not np.isfinite(separation_arcsec) or separation_arcsec < min_separation_arcsec:
        reasons.append(
            f"below_plate_resolution_{min_separation_arcsec:.1f}arcsec"
            f" (sep={separation_arcsec:.2f}\")"
        )

    dss_ok = r_mag is not None and np.isfinite(r_mag) and r_mag < max_r_mag
    dasch_ok = b_mag is not None and np.isfinite(b_mag) and b_mag < max_b_mag

    if not (dss_ok or dasch_ok):
        reasons.append(
            f"faint_target_below_plate_limit (R={r_mag}, B={b_mag}; requires R<{max_r_mag} or B<{max_b_mag})"
        )

    if reasons:
        return EligibilityResult(
            eligible=False,
            dss_eligible=False,
            dasch_eligible=False,
            reasons=tuple(reasons),
        )

    return EligibilityResult(
        eligible=True,
        dss_eligible=dss_ok,
        dasch_eligible=dasch_ok,
        reasons=(),
    )


def infer_band_from_color_slope(slope: float) -> str | None:
    """Infer the most likely photographic band (B/R/I) from d(m_plate - G)/d(BP-RP)."""
    for band, (lo, hi) in BAND_COLOR_SLOPE_RANGES.items():
        if lo <= slope <= hi:
            return band
    return None


def verify_plate_passband(
    calibrators: Sequence[FieldStarCalibrator],
    declared_band: str,
    *,
    min_stars: int = MIN_CALIBRATION_STARS,
    min_color_baseline: float = MIN_COLOR_BASELINE_MAG,
) -> tuple[bool, float | None, float | None, str | None, str | None]:
    """Empirically verify a plate's passband using Gaia DR3/DR4 field-star BP-RP colors.

    Fits ``(plate_inst_mag - gaia_g_mag) = c0 + c1 * gaia_bp_rp`` with 3-sigma
    MAD clipping to reject saturated or variable field stars, then checks that
    ``c1`` lies inside the physical range for ``declared_band``.

    Returns
    -------
    (passed, slope_c1, zero_point_c0, inferred_band, failure_reason)
    """
    band = _normalize_band(declared_band)
    if band not in BAND_COLOR_SLOPE_RANGES:
        return False, None, None, None, f"unsupported_band:{declared_band}"

    valid = [
        c
        for c in calibrators
        if np.isfinite(c.gaia_g_mag)
        and np.isfinite(c.gaia_bp_rp)
        and np.isfinite(c.plate_inst_mag)
        and np.isfinite(c.plate_mag_err)
        and c.plate_mag_err > 0.0
    ]
    if len(valid) < min_stars:
        return (
            False,
            None,
            None,
            None,
            f"insufficient_gaia_calibrators ({len(valid)} < {min_stars})",
        )

    colors = np.array([c.gaia_bp_rp for c in valid], dtype=float)
    diffs = np.array([c.plate_inst_mag - c.gaia_g_mag for c in valid], dtype=float)
    weights = np.array([1.0 / (c.plate_mag_err**2) for c in valid], dtype=float)

    color_span = float(np.ptp(colors))
    if color_span < min_color_baseline:
        return (
            False,
            None,
            None,
            None,
            f"narrow_color_baseline ({color_span:.2f} < {min_color_baseline:.2f} mag)",
        )

    # Initial weighted linear fit + one-step 3-sigma MAD outlier clip.
    def _wls_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
        w_sum = float(np.sum(w))
        x_bar = float(np.sum(w * x) / w_sum)
        y_bar = float(np.sum(w * y) / w_sum)
        dx = x - x_bar
        denom = float(np.sum(w * dx * dx))
        if denom <= 0.0:
            return 0.0, y_bar
        slope_val = float(np.sum(w * dx * (y - y_bar)) / denom)
        intercept_val = y_bar - slope_val * x_bar
        return slope_val, intercept_val

    slope, intercept = _wls_fit(colors, diffs, weights)
    resid = diffs - (intercept + slope * colors)
    mad = float(np.median(np.abs(resid - np.median(resid))))
    sigma_rob = 1.4826 * mad
    if sigma_rob > 1e-6:
        keep = np.abs(resid - np.median(resid)) <= 3.0 * sigma_rob
        if int(np.sum(keep)) >= min_stars and float(np.ptp(colors[keep])) >= min_color_baseline:
            slope, intercept = _wls_fit(colors[keep], diffs[keep], weights[keep])

    lo, hi = BAND_COLOR_SLOPE_RANGES[band]
    inferred = infer_band_from_color_slope(slope)
    if not (lo <= slope <= hi):
        return (
            False,
            slope,
            intercept,
            inferred,
            f"passband_mismatch (declared={band}, c1={slope:+.3f}, expected=[{lo:+.2f}, {hi:+.2f}], inferred={inferred})",
        )

    return True, slope, intercept, inferred, None


def evaluate_plate_integrity_gate(
    obs: PlateObservation,
    *,
    target_bp_rp: float = 0.70,
    known_bad_plate_ids: frozenset[str] = frozenset(),
) -> PlateGateVerdict:
    """Enforce the Plate Timestamp & Filter Integrity Gate on one plate.

    Checks:
    1. Known bad plate IDs, header defect/timing/WCS flags, and DASCH AFLAGS/BFLAGS.
    2. Timestamp consistency between ``epoch_year`` and ``mjd`` (< 1 day) and
       membership inside the survey's valid operational era (POSS-I, POSS-II,
       UKST/SERC, DASCH).
    3. WCS astrometric RMS against Gaia field stars (<= 1.5\").
    4. Empirical passband verification via Gaia DR3/DR4 field-star ``BP-RP``
       color slope before calibrating the target magnitude.
    """
    reasons: list[str] = []
    survey_key = _normalize_survey(obs.survey)
    band = _normalize_band(obs.declared_band)

    if obs.plate_id in known_bad_plate_ids:
        reasons.append(f"known_bad_plate_id:{obs.plate_id}")

    for flag in obs.header_flags:
        norm_flag = flag.strip().upper()
        if norm_flag in KNOWN_BAD_PLATE_FLAGS:
            reasons.append(f"flagged_plate_header:{norm_flag}")

    if obs.dasch_aflags != 0 or obs.dasch_bflags != 0:
        reasons.append(f"dasch_defect_flags (AFLAGS={obs.dasch_aflags}, BFLAGS={obs.dasch_bflags})")

    if not np.isfinite(obs.epoch_year) or not np.isfinite(obs.mjd):
        reasons.append("missing_or_nonfinite_timestamp")
    else:
        mjd_year = _mjd_to_decimal_year(obs.mjd)
        discrepancy_days = abs(mjd_year - obs.epoch_year) * 365.25
        if discrepancy_days > MAX_DATE_MJD_DISCREPANCY_DAYS:
            reasons.append(
                f"timestamp_mjd_mismatch ({discrepancy_days:.1f} d > {MAX_DATE_MJD_DISCREPANCY_DAYS:.1f} d)"
            )
        if survey_key in SURVEY_VALID_YEAR_RANGES:
            yr_lo, yr_hi = SURVEY_VALID_YEAR_RANGES[survey_key]
            if not (yr_lo <= obs.epoch_year <= yr_hi):
                reasons.append(
                    f"epoch_outside_survey_era ({survey_key} epoch={obs.epoch_year:.2f}, valid=[{yr_lo:.1f}, {yr_hi:.1f}])"
                )
        elif not (1885.0 <= obs.epoch_year <= 2003.0):
            reasons.append(f"epoch_outside_photographic_era ({obs.epoch_year:.2f})")

    if not np.isfinite(obs.wcs_rms_arcsec) or obs.wcs_rms_arcsec > MAX_WCS_RMS_ARCSEC:
        reasons.append(f"wcs_rms_exceeds_limit ({obs.wcs_rms_arcsec:.2f}\" > {MAX_WCS_RMS_ARCSEC:.2f}\")")

    if not np.isfinite(obs.target_inst_mag) or not np.isfinite(obs.target_mag_err) or obs.target_mag_err <= 0:
        reasons.append("invalid_target_photometry")

    # Empirical passband verification against Gaia field stars.
    slope: float | None = None
    zero_point: float | None = None
    inferred_band: str | None = None
    if obs.calibrators:
        pb_ok, slope, zero_point, inferred_band, pb_err = verify_plate_passband(
            obs.calibrators, band
        )
        if not pb_ok and pb_err is not None:
            reasons.append(pb_err)
    elif obs.reported_color_slope is not None and np.isfinite(obs.reported_color_slope):
        slope = float(obs.reported_color_slope)
        inferred_band = infer_band_from_color_slope(slope)
        lo, hi = BAND_COLOR_SLOPE_RANGES.get(band, (1.0, -1.0))
        if not (lo <= slope <= hi):
            reasons.append(
                f"passband_mismatch (declared={band}, c1={slope:+.3f}, expected=[{lo:+.2f}, {hi:+.2f}], inferred={inferred_band})"
            )
        zero_point = 0.0
    else:
        reasons.append("missing_gaia_passband_calibrators")

    passed = len(reasons) == 0
    cal_mag: float | None = None
    cal_err: float | None = None
    if passed:
        zp = 0.0 if zero_point is None else zero_point
        # Transform instrumental plate magnitude onto the Gaia G-anchored passband
        # zero point while preserving the declared band's color term.
        if obs.calibrators and slope is not None:
            cal_mag = float(obs.target_inst_mag - zp)
        else:
            cal_mag = float(obs.target_inst_mag)
        # Add small calibration uncertainty when transforming via field stars.
        cal_err = float(np.hypot(obs.target_mag_err, 0.05 if obs.calibrators else 0.0))

    return PlateGateVerdict(
        plate_id=obs.plate_id,
        survey=obs.survey,
        declared_band=band,
        epoch_year=obs.epoch_year,
        passed=passed,
        reasons=tuple(reasons),
        empirical_color_slope=slope,
        inferred_band=inferred_band,
        zero_point=zero_point,
        calibrated_mag=cal_mag,
        calibrated_mag_err=cal_err,
    )


def evaluate_historical_variability(
    *,
    target_name: str,
    ra_deg: float,
    dec_deg: float,
    separation_arcsec: float,
    plates: Sequence[PlateObservation],
    modern_r_mag: float | None = None,
    modern_r_err: float = 0.05,
    modern_b_mag: float | None = None,
    modern_b_err: float = 0.05,
    modern_epoch_year: float = 2026.0,
    target_bp_rp: float = 0.70,
    plate_sys_floor_mag: float = DEFAULT_PLATE_SYS_FLOOR_MAG,
    known_bad_plate_ids: frozenset[str] = frozenset(),
) -> HistoricalVariabilityReport:
    """Evaluate multi-decade archival plate vs. modern ZTF/Rubin brightness.

    Enforces:
    1. Bright (R < 20 or B < 17) and resolved (sep >= 1.5\") eligibility.
    2. Plate Timestamp & Filter Integrity Gate on every archival plate.
    3. Band-matched multi-decade brightness comparison and internal scatter check
       to distinguish active quasars from static galaxy-galaxy blends.
    """
    elig = check_plate_eligibility(
        separation_arcsec=separation_arcsec,
        r_mag=modern_r_mag,
        b_mag=modern_b_mag,
    )
    if not elig.eligible:
        return HistoricalVariabilityReport(
            target_name=target_name,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            eligibility=elig,
            classification="INELIGIBLE_SKIPPED",
            historical_agn_variable=False,
            n_plates_total=len(plates),
            n_plates_passed=0,
            n_plates_rejected=len(plates),
            verdicts=(),
        )

    verdicts = tuple(
        evaluate_plate_integrity_gate(
            p, target_bp_rp=target_bp_rp, known_bad_plate_ids=known_bad_plate_ids
        )
        for p in plates
    )
    passed = [v for v in verdicts if v.passed and v.calibrated_mag is not None]
    n_passed = len(passed)
    n_rejected = len(verdicts) - n_passed

    if n_passed == 0:
        return HistoricalVariabilityReport(
            target_name=target_name,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            eligibility=elig,
            classification="INSUFFICIENT_VALID_PLATES",
            historical_agn_variable=False,
            n_plates_total=len(plates),
            n_plates_passed=0,
            n_plates_rejected=n_rejected,
            verdicts=verdicts,
        )

    # Choose the primary comparison band with both valid historical plates and modern photometry.
    band_candidates: list[tuple[str, list[PlateGateVerdict], float, float]] = []
    if modern_r_mag is not None and np.isfinite(modern_r_mag):
        r_plates = [v for v in passed if v.declared_band == "R"]
        if r_plates:
            band_candidates.append(("R", r_plates, float(modern_r_mag), float(modern_r_err)))
    if modern_b_mag is not None and np.isfinite(modern_b_mag):
        b_plates = [v for v in passed if v.declared_band == "B"]
        if b_plates:
            band_candidates.append(("B", b_plates, float(modern_b_mag), float(modern_b_err)))

    if not band_candidates:
        return HistoricalVariabilityReport(
            target_name=target_name,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            eligibility=elig,
            classification="INSUFFICIENT_VALID_PLATES",
            historical_agn_variable=False,
            n_plates_total=len(plates),
            n_plates_passed=n_passed,
            n_plates_rejected=n_rejected,
            verdicts=verdicts,
        )

    # Prefer the band with more valid plates (tie-break to R for DSS/Rubin continuity).
    band_candidates.sort(key=lambda item: (len(item[1]), 1 if item[0] == "R" else 0), reverse=True)
    comp_band, comp_plates, mod_mag, mod_err = band_candidates[0]

    mags = np.array([float(v.calibrated_mag) for v in comp_plates], dtype=float)
    errs = np.array(
        [
            float(np.hypot(v.calibrated_mag_err or 0.15, plate_sys_floor_mag))
            for v in comp_plates
        ],
        dtype=float,
    )
    weights = 1.0 / (errs**2)
    hist_mag = float(np.sum(weights * mags) / np.sum(weights))
    hist_err = float(np.sqrt(1.0 / np.sum(weights)))

    delta_mag = float(mod_mag - hist_mag)
    tot_err = float(np.hypot(hist_err, mod_err))
    significance = abs(delta_mag) / tot_err if tot_err > 0.0 else 0.0

    min_epoch = min(v.epoch_year for v in comp_plates)
    baseline_years = float(modern_epoch_year - min_epoch)

    internal_chi2_red: float | None = None
    internal_amp: float | None = None
    if len(comp_plates) >= 3:
        internal_chi2_red = float(np.sum(((mags - hist_mag) / errs) ** 2) / (len(comp_plates) - 1))
        internal_amp = float(np.ptp(mags))

    decade_var = abs(delta_mag) >= MIN_DECADE_SHIFT_MAG and significance >= MIN_DECADE_SIGNIFICANCE
    internal_var = (
        internal_chi2_red is not None
        and internal_amp is not None
        and internal_chi2_red >= MIN_INTERNAL_REDUCED_CHI2
        and internal_amp >= MIN_INTERNAL_AMPLITUDE_MAG
    )
    is_variable = bool(decade_var or internal_var)
    classification = "ACTIVE_QUASAR_CONFIRMED" if is_variable else "STATIC_OR_LOW_AMP"

    return HistoricalVariabilityReport(
        target_name=target_name,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        eligibility=elig,
        classification=classification,
        historical_agn_variable=is_variable,
        n_plates_total=len(plates),
        n_plates_passed=n_passed,
        n_plates_rejected=n_rejected,
        baseline_years=baseline_years,
        comparison_band=comp_band,
        historical_mag=hist_mag,
        historical_mag_err=hist_err,
        modern_mag=mod_mag,
        modern_mag_err=mod_err,
        delta_mag_decade=delta_mag,
        delta_mag_significance=significance,
        internal_reduced_chi2=internal_chi2_red,
        internal_amplitude_mag=internal_amp,
        verdicts=verdicts,
    )


def fetch_dss_plate_metadata_cached(
    ra_deg: float,
    dec_deg: float,
    *,
    surveys: Sequence[str] = ("DSS1 Red", "DSS2 Red", "DSS2 Blue"),
    radius_arcmin: float = 3.0,
    cache: ArchiveQueryCache | None = None,
    cache_path: Path | str = Path("data/cache/archive_cache.sqlite"),
    force_refresh: bool = False,
    fetcher: Callable[[], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Fetch DSS/POSS-I/POSS-II plate headers via ``astroquery.skyview`` with SQLite caching."""
    qcache = cache or ArchiveQueryCache(cache_path)
    params = {
        "ra_deg": round(float(ra_deg), 6),
        "dec_deg": round(float(dec_deg), 6),
        "surveys": list(surveys),
        "radius_arcmin": float(radius_arcmin),
    }

    def _default_skyview_fetch() -> list[dict[str, Any]]:
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astropy.time import Time
        from astroquery.skyview import SkyView

        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        records: list[dict[str, Any]] = []
        for sv in surveys:
            hdul_list = SkyView.get_images(
                position=coord,
                survey=[sv],
                radius=radius_arcmin * u.arcmin,
            )
            for idx, hdul in enumerate(hdul_list):
                hdr = hdul[0].header
                date_obs = str(hdr.get("DATE-OBS", ""))
                plate_id = str(hdr.get("PLATEID", f"{sv.replace(' ', '_')}_{idx}"))
                mjd_val: float | None = None
                year_val: float | None = None
                if date_obs:
                    try:
                        t = Time(date_obs)
                        mjd_val = float(t.mjd)
                        year_val = float(t.jyear)
                    except Exception:
                        pass
                records.append(
                    {
                        "plate_id": plate_id,
                        "survey": sv,
                        "date_obs": date_obs,
                        "mjd": mjd_val,
                        "epoch_year": year_val,
                        "band": "B" if "BLUE" in sv.upper() else ("I" if "IR" in sv.upper() else "R"),
                    }
                )
        return records

    return list(
        qcache.get_or_fetch(
            "skyview_dss_plates",
            params,
            fetcher or _default_skyview_fetch,
            force_refresh=force_refresh,
        )
    )


def fetch_dasch_dr7_epochs_cached(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_arcsec: float = 5.0,
    cache: ArchiveQueryCache | None = None,
    cache_path: Path | str = Path("data/cache/archive_cache.sqlite"),
    force_refresh: bool = False,
    fetcher: Callable[[], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Fetch DASCH DR7 historical light-curve epochs via ``daschlab`` with SQLite caching."""
    qcache = cache or ArchiveQueryCache(cache_path)
    params = {
        "ra_deg": round(float(ra_deg), 6),
        "dec_deg": round(float(dec_deg), 6),
        "radius_arcsec": float(radius_arcsec),
    }

    def _default_dasch_fetch() -> list[dict[str, Any]]:
        try:
            import daschlab  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency 'daschlab' is required for live DASCH DR7 queries. "
                "Install it or supply cached/injected records."
            ) from exc

        sess = daschlab.open_session()
        sess.select_target(ra_deg=float(ra_deg), dec_deg=float(dec_deg))
        refcat = sess.refcat()
        lc = sess.lightcurve(refcat[0])
        records: list[dict[str, Any]] = []
        for row in lc:
            mjd_val = float(row["mjd"])
            records.append(
                {
                    "plate_id": str(row.get("platenum", "DASCH")),
                    "survey": "DASCH",
                    "declared_band": "B",
                    "mjd": mjd_val,
                    "epoch_year": _mjd_to_decimal_year(mjd_val),
                    "target_inst_mag": float(row["magcal_magdep"]),
                    "target_mag_err": float(row.get("magcal_local_rms", 0.15)),
                    "dasch_aflags": int(row.get("AFLAGS", 0)),
                    "dasch_bflags": int(row.get("BFLAGS", 0)),
                }
            )
        return records

    return list(
        qcache.get_or_fetch(
            "dasch_dr7_epochs",
            params,
            fetcher or _default_dasch_fetch,
            force_refresh=force_refresh,
        )
    )
