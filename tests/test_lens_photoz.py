"""Unit tests for DESI Legacy Survey DR10 red-sequence deflector photo-z estimation."""

from __future__ import annotations

from gravlens_rubin.lens_photoz import estimate_deflector_photo_z


def test_spectroscopic_calibrators_within_one_sigma() -> None:
    # DES J2100-4452 (spec z_d = 0.203, resolved SER)
    r_2100 = estimate_deflector_photo_z(
        flux_g=15.78,
        flux_r=49.53,
        flux_i=76.99,
        flux_z=103.41,
        flux_w1=104.8,
        z_source=0.920,
        is_residual_photometry=False,
    )
    assert r_2100.quality_flag == "RESOLVED_MULTI_BAND"
    assert abs(r_2100.z_lens_median - 0.203) < r_2100.z_lens_sigma

    # DES J0407-5006 (spec z_d = 0.595, residual aperture)
    r_0407 = estimate_deflector_photo_z(
        flux_g=0.15,
        flux_r=0.61,
        flux_z=1.96,
        z_source=1.515,
        is_residual_photometry=True,
    )
    assert r_0407.quality_flag == "RESIDUAL_RED_SEQUENCE"
    assert abs(r_0407.z_lens_median - 0.595) < r_0407.z_lens_sigma


def test_resolved_dev_deflectors_and_g_dropout_monotonicity() -> None:
    # J0504-2446 (z_s = 0.771, g-dropout DEV galaxy)
    r_0504 = estimate_deflector_photo_z(
        flux_g=-0.07,
        flux_r=5.86,
        flux_i=12.82,
        flux_z=18.87,
        flux_w1=39.0,
        z_source=0.771,
        is_residual_photometry=False,
    )
    # J1206-2543 (z_s = 1.765, redder DEV galaxy)
    r_1206 = estimate_deflector_photo_z(
        flux_g=0.27,
        flux_r=1.38,
        flux_i=3.12,
        flux_z=7.07,
        flux_w1=25.4,
        z_source=1.765,
        is_residual_photometry=False,
    )
    assert r_0504.quality_flag == "RESOLVED_MULTI_BAND"
    assert r_1206.quality_flag == "RESOLVED_MULTI_BAND"
    assert 0.30 < r_0504.z_lens_median < 0.671
    assert r_1206.z_lens_median > r_0504.z_lens_median + 0.15
    assert r_0504.z_lens_p16 < r_0504.z_lens_median < r_0504.z_lens_p84
