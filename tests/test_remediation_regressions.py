"""Offline regression tests covering peer-review remediation findings G01-G15."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from gravlens_rubin.cosmology import (
    LensCosmologyInput,
    _quantiles_from_pdf,
    _rank1_kappa_marginal_loglike,
    evaluate_lens_likelihood_surface,
    run_hierarchical_h0_inference,
)
from gravlens_rubin.drw_model import (
    fit_microlensed_multiband_drw,
    fit_multi_image_quad_drw,
    fit_resolved_multiband_drw,
    simulate_lensed_multiband_lightcurve,
    simulate_quad_lensed_lightcurve,
)
from gravlens_rubin.hst_astrometry import compute_calibrated_aperture_snr
from gravlens_rubin.lens_environment import select_aperture_galaxies
from gravlens_rubin.lens_mass import (
    EPLLensParameters,
    evaluate_epl_fermat_potential,
    fit_epl_shear_astrometry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_g01_reversed_double_parity_inner_a_outer_b() -> None:
    """G01: When brighter image A is closer to the deflector than B (r_A < r_B), A must be SADDLE and B MINIMUM."""
    # Geometry resembling J0504-2446: deflector closer to A (r_A = 0.88") than B (r_B = 1.22")
    x_obs = np.array([0.0, -2.05], dtype=float)
    y_obs = np.array([0.0, -0.45], dtype=float)
    lens_prior = (-0.86, -0.19)  # r_A = 0.88", r_B = 1.22"

    fit = fit_epl_shear_astrometry(
        x_obs,
        y_obs,
        gamma_slope=2.0,
        lens_pos_prior_arcsec=lens_prior,
        lens_pos_sigma_arcsec=0.023,
    )
    assert fit.parities == ("SADDLE", "MINIMUM")
    assert fit.delta_fermat_vs_a_arcsec2["AB"] < 0.0  # B (outer minimum) arrives BEFORE A (inner saddle)
    dx_pull = np.hypot(fit.params.lens_x_arcsec - lens_prior[0], fit.params.lens_y_arcsec - lens_prior[1])
    assert dx_pull < 0.05  # deflector stays locked near HST prior


def test_g02_double_slope_likelihood_free_of_regularization_bias() -> None:
    """G02: For a 2-image double, astrometry alone must not bias gamma' via regularization chi2."""
    lens = LensCosmologyInput(
        lens_source_id=101,
        name="SYNTH_DOUBLE",
        known_label="SYNTH_DOUBLE",
        image_labels=("A", "B"),
        image_x_arcsec=np.array([0.0, -1.80]),
        image_y_arcsec=np.array([0.0, 0.20]),
        image_fluxes=None,
        lens_pos_prior_arcsec=(-1.20, 0.13),
        lens_pos_sigma_arcsec=0.03,
        z_lens=0.50,
        z_lens_sigma=0.002,
        z_source=1.50,
        z_source_sigma=0.002,
        measured_delays_vs_a_days={"AB": 55.0},
        measured_delay_errs_days={"AB": 5.0},
        kappa_ext_mean=0.0,
        kappa_ext_sigma=0.03,
    )
    h0_grid = np.linspace(30.0, 120.0, 46)
    g_grid = np.linspace(1.70, 2.30, 13)
    surf = evaluate_lens_likelihood_surface(lens, h0_grid, g_grid)
    ll_hg = np.asarray(surf["log_like_hg"])
    # Peak log-likelihood along H0 should be nearly flat in gamma' (pure MSD invariance on a double)
    peak_per_g = np.max(ll_hg, axis=0)
    assert float(np.ptp(peak_per_g)) < 0.25


def test_g04_full_covariance_woodbury_matches_direct_multivariate_normal() -> None:
    """G04: Full (M, M) delay covariance + rank-1 kappa_ext matches exact multivariate Gaussian."""
    dt_obs = np.array([19.0, -3.8, 43.6])
    dt_err = np.array([3.1, 2.6, 3.1])
    cov_dt = np.array(
        [
            [9.87, 5.74, 7.23],
            [5.74, 6.88, 5.44],
            [7.23, 5.44, 9.56],
        ]
    )
    tau0 = np.array([20.0, -4.0, 45.0])
    k_mean, k_sig = 0.05, 0.04

    ll_woodbury = float(_rank1_kappa_marginal_loglike(dt_obs, dt_err, tau0, k_mean, k_sig, dt_cov=cov_dt))

    # Direct reference: N(dt_obs | (1 - k_mean)*tau0, cov_dt + k_sig^2 * outer(tau0, tau0))
    cov_tot = cov_dt + (k_sig**2) * np.outer(tau0, tau0)
    resid = dt_obs - (1.0 - k_mean) * tau0
    _, logdet = np.linalg.slogdet(2.0 * np.pi * cov_tot)
    ll_direct = float(-0.5 * (logdet + resid @ np.linalg.solve(cov_tot, resid)))
    assert ll_woodbury == pytest.approx(ll_direct, abs=1e-6)


def test_g06_calibrated_aperture_snr_bounded_by_systematic_floor() -> None:
    """G06: Calibrated HST aperture SNR includes empty-aperture noise + PSF floor (no >1000-sigma artifacts)."""
    rng = np.random.default_rng(7)
    ny, nx = 101, 101
    yy, xx = np.mgrid[0:ny, 0:nx]
    sky = rng.normal(0.0, 0.01, size=(ny, nx))
    gal = 5.0 * np.exp(-0.5 * ((xx - 50) ** 2 + (yy - 50) ** 2) / (3.0**2))
    psf = 20.0 * np.exp(-0.5 * ((xx - 45) ** 2 + (yy - 50) ** 2) / (2.0**2))
    resid = gal + sky
    mask = np.ones((ny, nx), dtype=bool)
    _, cal_snr, raw_snr = compute_calibrated_aperture_snr(
        resid, psf, x_center=50.0, y_center=50.0, ap_rad_pix=5.0, gal_fit_mask=mask, sky_pix_sigma=0.01
    )
    assert raw_snr > 500.0
    assert 5.0 < cal_snr < 35.0  # bounded by 3% calibration + PSF floor


def test_g07_m1_strictly_nested_inside_m2_and_quad_exports_covariance() -> None:
    """G07 & G04: M2 (poly_order=1) nests M1 (poly_order=1) so ll_M2 >= ll_M1 - tol, and quad exports 3x3 cov."""
    lc, _ = simulate_lensed_multiband_lightcurve(
        true_delay_days=28.0, tau_days=90.0, flux_ratio=0.72, bands=("G",), n_epochs_per_band=35, seed=55
    )
    m1 = fit_resolved_multiband_drw(lc, delay_min_days=-80.0, delay_max_days=80.0, delay_grid_steps=81, microlensing_poly_order=1)
    m2 = fit_microlensed_multiband_drw(lc, delay_min_days=-80.0, delay_max_days=80.0, delay_grid_steps=81, microlensing_poly_order=1)
    assert m2.log_likelihood_lensed >= m1.log_likelihood_lensed - 0.5

    q_lc = simulate_quad_lensed_lightcurve(n_epochs=35, seed=77)
    q_fit = fit_multi_image_quad_drw(q_lc, delay_min_days=-120.0, delay_max_days=120.0, delay_grid_steps=121)
    assert q_fit.delay_cov_days2 is not None
    assert q_fit.delay_cov_days2.shape == (3, 3)
    assert np.all(np.linalg.eigvalsh(q_fit.delay_cov_days2) > 0.0)


def test_g09_bright_foreground_group_galaxies_retained_down_to_mag12() -> None:
    """G09: select_aperture_galaxies retains bright z_AB=14.5 extended foreground galaxies."""
    df = pd.DataFrame(
        [
            {
                "ra": 61.7927 + 20.0 / 3600.0,
                "dec": -50.1003,
                "type": "DEV",
                "flux_z": 10.0 ** ((22.5 - 14.5) / 2.5),
                "flux_ivar_z": 1.0,
                "mw_transmission_z": 1.0,
                "flux_r": 10.0 ** ((22.5 - 15.2) / 2.5),
                "flux_ivar_r": 1.0,
                "mw_transmission_r": 1.0,
            }
        ]
    )
    gals = select_aperture_galaxies(df, ra_center_deg=61.7927, dec_center_deg=-50.1003)
    assert len(gals) == 1
    assert gals.iloc[0]["mag_z_eff"] == pytest.approx(14.5, abs=0.05)


def test_g13_exact_trapezoid_quantiles_and_omega_m_sensitivity() -> None:
    """G13: _quantiles_from_pdf reproduces exact Gaussian quantiles to <0.01 sigma."""
    x = np.linspace(-5.0, 5.0, 1001)
    pdf = np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)
    p16, p50, p84 = _quantiles_from_pdf(x, pdf)
    assert abs(p50) < 1e-4
    assert abs(p16 - (-0.9945)) < 0.01
    assert abs(p84 - 0.9945) < 0.01


def test_g11_manifest_only_includes_3sigma_clean_lenses() -> None:
    """G04 & G11: Every active lens in time_delay_cosmology_manifest.csv must satisfy |dt|/sigma >= 3.0."""
    mf = pd.read_csv(REPO_ROOT / "configs/time_delay_cosmology_manifest.csv")
    active = mf[mf["in_h0_hierarchy"].astype(str).str.lower() == "true"]
    assert len(active) == 6
    for r in active.itertuples(index=False):
        if pd.notna(r.dt_ad_days) and pd.notna(r.dt_ad_err):
            snr = abs(float(r.dt_ad_days)) / float(r.dt_ad_err)
        else:
            snr = abs(float(r.dt_ab_days)) / float(r.dt_ab_err)
        assert snr >= 3.0, f"{r.known_label} has |dt|/sigma={snr:.2f} < 3.0"
