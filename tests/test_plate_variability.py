"""Offline unit and regression tests for archival plate variability checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gravlens_rubin.archive_cache import ArchiveQueryCache
from gravlens_rubin.plate_variability import (
    FieldStarCalibrator,
    PlateObservation,
    check_plate_eligibility,
    evaluate_historical_variability,
    evaluate_plate_integrity_gate,
    fetch_dasch_dr7_epochs_cached,
    fetch_dss_plate_metadata_cached,
    verify_plate_passband,
)


def _year_to_mjd(year: float) -> float:
    return 51544.5 + (year - 2000.0) * 365.25


def _make_calibrators(
    *,
    zero_point: float,
    slope: float,
    n_stars: int = 8,
    noise: float = 0.02,
) -> tuple[FieldStarCalibrator, ...]:
    rng = np.random.default_rng(42)
    colors = np.linspace(0.4, 2.0, n_stars)
    g_mags = np.linspace(13.5, 17.0, n_stars)
    stars = []
    for g_mag, bp_rp in zip(g_mags, colors, strict=True):
        inst = g_mag + zero_point + slope * bp_rp + float(rng.normal(0.0, noise))
        stars.append(
            FieldStarCalibrator(
                gaia_g_mag=float(g_mag),
                gaia_bp_rp=float(bp_rp),
                plate_inst_mag=float(inst),
                plate_mag_err=0.08,
            )
        )
    return tuple(stars)


def test_eligibility_restricts_to_bright_and_resolved_candidates() -> None:
    # Faint candidate (R=20.4, B=21.1) must be skipped
    faint = check_plate_eligibility(separation_arcsec=2.2, r_mag=20.4, b_mag=21.1)
    assert not faint.eligible
    assert any("faint_target_below_plate_limit" in r for r in faint.reasons)

    # Sub-arcsecond bright candidate (< 1.5") must be skipped
    subarc = check_plate_eligibility(separation_arcsec=0.80, r_mag=18.2, b_mag=16.5)
    assert not subarc.eligible
    assert any("below_plate_resolution" in r for r in subarc.reasons)

    # Bright R < 20, wide >= 1.5" is DSS-eligible only
    dss_only = check_plate_eligibility(separation_arcsec=2.1, r_mag=18.6, b_mag=18.9)
    assert dss_only.eligible
    assert dss_only.dss_eligible
    assert not dss_only.dasch_eligible

    # Very bright B < 17, wide >= 1.5" is both DSS and DASCH eligible
    both = check_plate_eligibility(separation_arcsec=2.5, r_mag=16.2, b_mag=16.6)
    assert both.eligible
    assert both.dss_eligible
    assert both.dasch_eligible


def test_empirical_passband_verification_catches_mislabeled_plate() -> None:
    # Genuine Red plate (slope ~ -0.15)
    red_stars = _make_calibrators(zero_point=1.20, slope=-0.15)
    ok_red, slope_red, zp_red, inferred_red, err_red = verify_plate_passband(red_stars, "R")
    assert ok_red
    assert err_red is None
    assert inferred_red == "R"
    assert slope_red is not None and -0.25 < slope_red < -0.05
    assert zp_red is not None and abs(zp_red - 1.20) < 0.08

    # Same Red plate mislabeled as Blue -> must FAIL Color Blind Date++ check!
    ok_bad, _, _, inferred_bad, err_bad = verify_plate_passband(red_stars, "B")
    assert not ok_bad
    assert inferred_bad == "R"
    assert err_bad is not None and "passband_mismatch" in err_bad


def test_plate_timestamp_and_integrity_gate_rejects_known_errors() -> None:
    red_stars = _make_calibrators(zero_point=0.50, slope=-0.12)
    blue_stars = _make_calibrators(zero_point=0.30, slope=0.72)

    # 1. Misdated POSS-I plate (year 1978 outside 1949-1958.5)
    misdated = PlateObservation(
        plate_id="POSSI_BAD_01",
        survey="POSS-I",
        declared_band="R",
        epoch_year=1978.0,
        mjd=_year_to_mjd(1978.0),
        target_inst_mag=18.5,
        target_mag_err=0.12,
        calibrators=red_stars,
    )
    v_misdated = evaluate_plate_integrity_gate(misdated)
    assert not v_misdated.passed
    assert any("epoch_outside_survey_era" in r for r in v_misdated.reasons)

    # 2. DATE-OBS / MJD discrepancy (> 1 day)
    mjd_mismatch = PlateObservation(
        plate_id="POSSII_MJD_02",
        survey="POSS-II",
        declared_band="R",
        epoch_year=1992.5,
        mjd=_year_to_mjd(1992.5) + 45.0,
        target_inst_mag=18.5,
        target_mag_err=0.12,
        calibrators=red_stars,
    )
    v_mjd = evaluate_plate_integrity_gate(mjd_mismatch)
    assert not v_mjd.passed
    assert any("timestamp_mjd_mismatch" in r for r in v_mjd.reasons)

    # 3. DASCH defect flags + high WCS RMS
    bad_dasch = PlateObservation(
        plate_id="DASCH_B_999",
        survey="DASCH",
        declared_band="B",
        epoch_year=1935.4,
        mjd=_year_to_mjd(1935.4),
        target_inst_mag=16.4,
        target_mag_err=0.15,
        calibrators=blue_stars,
        wcs_rms_arcsec=2.4,
        dasch_aflags=4,
    )
    v_dasch = evaluate_plate_integrity_gate(bad_dasch)
    assert not v_dasch.passed
    assert any("dasch_defect_flags" in r for r in v_dasch.reasons)
    assert any("wcs_rms_exceeds_limit" in r for r in v_dasch.reasons)


def test_historical_variability_confirms_active_quasar_and_excludes_bad_plates() -> None:
    red_stars_1 = _make_calibrators(zero_point=0.40, slope=-0.10)
    red_stars_2 = _make_calibrators(zero_point=0.10, slope=-0.14)
    blue_stars = _make_calibrators(zero_point=0.20, slope=0.70)

    plates = [
        # Valid POSS-I Red (1954): calibrated mag ~ 19.30
        PlateObservation(
            plate_id="POSSI_E_1954",
            survey="POSS-I",
            declared_band="R",
            epoch_year=1954.2,
            mjd=_year_to_mjd(1954.2),
            target_inst_mag=19.70,
            target_mag_err=0.12,
            calibrators=red_stars_1,
        ),
        # Valid POSS-II Red (1991): calibrated mag ~ 19.20
        PlateObservation(
            plate_id="POSSII_F_1991",
            survey="POSS-II",
            declared_band="R",
            epoch_year=1991.6,
            mjd=_year_to_mjd(1991.6),
            target_inst_mag=19.30,
            target_mag_err=0.10,
            calibrators=red_stars_2,
        ),
        # Mislabeled Blue plate claiming to be Red with wildly wrong mag -> MUST BE EXCLUDED
        PlateObservation(
            plate_id="UKST_MISLABELED",
            survey="UKST",
            declared_band="R",
            epoch_year=1982.3,
            mjd=_year_to_mjd(1982.3),
            target_inst_mag=15.00,
            target_mag_err=0.10,
            calibrators=blue_stars,
        ),
    ]

    # Modern Rubin/ZTF R = 18.25 -> ~1.0 mag brighter than 1954-1991 plates!
    report = evaluate_historical_variability(
        target_name="J0504-2446-bright-test",
        ra_deg=76.1616,
        dec_deg=-24.7751,
        separation_arcsec=2.10,
        plates=plates,
        modern_r_mag=18.25,
        modern_r_err=0.04,
        modern_epoch_year=2026.0,
    )
    assert report.eligibility.eligible
    assert report.n_plates_total == 3
    assert report.n_plates_passed == 2
    assert report.n_plates_rejected == 1
    assert report.historical_agn_variable is True
    assert report.classification == "ACTIVE_QUASAR_CONFIRMED"
    assert report.baseline_years is not None and report.baseline_years > 70.0
    assert report.delta_mag_decade is not None and report.delta_mag_decade < -0.80
    assert report.delta_mag_significance is not None and report.delta_mag_significance >= 5.0


def test_historical_variability_flags_static_galaxy_blend_and_skips_ineligible() -> None:
    red_stars = _make_calibrators(zero_point=0.0, slope=-0.12)
    plates = [
        PlateObservation(
            plate_id="POSSI_1953",
            survey="POSS-I",
            declared_band="R",
            epoch_year=1953.5,
            mjd=_year_to_mjd(1953.5),
            target_inst_mag=18.42,
            target_mag_err=0.12,
            calibrators=red_stars,
        ),
        PlateObservation(
            plate_id="POSSII_1994",
            survey="POSS-II",
            declared_band="R",
            epoch_year=1994.8,
            mjd=_year_to_mjd(1994.8),
            target_inst_mag=18.48,
            target_mag_err=0.10,
            calibrators=red_stars,
        ),
    ]

    static_rep = evaluate_historical_variability(
        target_name="StaticGalaxyBlend",
        ra_deg=180.0,
        dec_deg=-10.0,
        separation_arcsec=2.0,
        plates=plates,
        modern_r_mag=18.45,
        modern_r_err=0.04,
    )
    assert static_rep.classification == "STATIC_OR_LOW_AMP"
    assert static_rep.historical_agn_variable is False

    skipped_rep = evaluate_historical_variability(
        target_name="CompactFaintLens",
        ra_deg=89.3979,
        dec_deg=-29.9932,
        separation_arcsec=0.80,
        plates=plates,
        modern_r_mag=20.5,
    )
    assert skipped_rep.classification == "INELIGIBLE_SKIPPED"
    assert skipped_rep.n_plates_passed == 0


def test_archive_cache_caches_dss_and_dasch_queries(tmp_path: Path) -> None:
    cache = ArchiveQueryCache(tmp_path / "plate_cache.sqlite")
    dss_calls = {"n": 0}
    dasch_calls = {"n": 0}

    def fake_dss() -> list[dict[str, object]]:
        dss_calls["n"] += 1
        return [{"plate_id": "XE123", "survey": "DSS1 Red", "epoch_year": 1954.1, "band": "R"}]

    def fake_dasch() -> list[dict[str, object]]:
        dasch_calls["n"] += 1
        return [{"plate_id": "rh12345", "survey": "DASCH", "epoch_year": 1938.2, "declared_band": "B"}]

    r1 = fetch_dss_plate_metadata_cached(76.16, -24.77, cache=cache, fetcher=fake_dss)
    r2 = fetch_dss_plate_metadata_cached(76.16, -24.77, cache=cache, fetcher=fake_dss)
    assert r1 == r2
    assert dss_calls["n"] == 1

    d1 = fetch_dasch_dr7_epochs_cached(76.16, -24.77, cache=cache, fetcher=fake_dasch)
    d2 = fetch_dasch_dr7_epochs_cached(76.16, -24.77, cache=cache, fetcher=fake_dasch)
    assert d1 == d2
    assert dasch_calls["n"] == 1
