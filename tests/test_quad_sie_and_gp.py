"""Unit tests for SIE+shear Fermat-potential lens modeling and simultaneous N-image Quad GP."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize

from gravlens_rubin.drw_model import fit_multi_image_quad_drw, simulate_quad_lensed_lightcurve
from gravlens_rubin.lens_mass import (
    SIELensParameters,
    evaluate_fermat_potential,
    evaluate_jacobian_and_parity,
    fermat_diff_to_days,
    fit_sie_shear_astrometry,
    infer_h0_from_delay,
    sie_shear_deflection_and_potential,
    time_delay_distance_mpc,
)


def test_sie_shear_potential_gradient_matches_deflection() -> None:
    """Verify grad(psi) == (alpha_x, alpha_y) across arbitrary ellipticity, PA, and external shear."""
    kw = {
        "theta_e_arcsec": 1.25,
        "axis_ratio_q": 0.72,
        "pa_deg_eon": 37.5,
        "gamma1": 0.06,
        "gamma2": -0.04,
        "lens_x_arcsec": 0.08,
        "lens_y_arcsec": -0.05,
        "core_soft_arcsec": 1e-8,
    }
    pts = [(0.85, 0.42), (-0.63, 0.91), (-0.55, -0.77), (0.95, -0.38)]
    eps = 1e-6
    for x0, y0 in pts:
        ax, ay, _ = sie_shear_deflection_and_potential(x0, y0, **kw)
        _, _, psi_xp = sie_shear_deflection_and_potential(x0 + eps, y0, **kw)
        _, _, psi_xm = sie_shear_deflection_and_potential(x0 - eps, y0, **kw)
        _, _, psi_yp = sie_shear_deflection_and_potential(x0, y0 + eps, **kw)
        _, _, psi_ym = sie_shear_deflection_and_potential(x0, y0 - eps, **kw)
        dpsi_dx = float((psi_xp - psi_xm) / (2.0 * eps))
        dpsi_dy = float((psi_yp - psi_ym) / (2.0 * eps))
        assert dpsi_dx == pytest.approx(float(ax), abs=1e-6)
        assert dpsi_dy == pytest.approx(float(ay), abs=1e-6)


def test_sie_quad_inversion_parities_and_h0_recovery() -> None:
    """Forward-solve a 4-image SIE+shear quad, then verify astrometric inversion, parities, and H0."""
    true_params = SIELensParameters(
        theta_e_arcsec=1.15,
        axis_ratio_q=0.78,
        pa_deg_eon=32.0,
        gamma1=0.04,
        gamma2=-0.02,
        lens_x_arcsec=0.02,
        lens_y_arcsec=-0.03,
        source_x_arcsec=0.05,
        source_y_arcsec=0.03,
    )

    # Solve lens equation theta - alpha(theta) = beta from 4 quadrant seeds around the Einstein ring
    img_coords: list[tuple[float, float]] = []
    for ang_deg in (30.0, 125.0, 215.0, 305.0):
        x_seed = 1.15 * np.cos(np.deg2rad(ang_deg))
        y_seed = 1.15 * np.sin(np.deg2rad(ang_deg))

        def _lens_eq(xy: np.ndarray) -> np.ndarray:
            ax, ay, _ = sie_shear_deflection_and_potential(
                xy[0],
                xy[1],
                theta_e_arcsec=true_params.theta_e_arcsec,
                axis_ratio_q=true_params.axis_ratio_q,
                pa_deg_eon=true_params.pa_deg_eon,
                gamma1=true_params.gamma1,
                gamma2=true_params.gamma2,
                lens_x_arcsec=true_params.lens_x_arcsec,
                lens_y_arcsec=true_params.lens_y_arcsec,
            )
            return np.array([xy[0] - float(ax) - true_params.source_x_arcsec, xy[1] - float(ay) - true_params.source_y_arcsec])

        sol = optimize.root(_lens_eq, np.array([x_seed, y_seed]), tol=1e-12)
        assert sol.success
        img_coords.append((float(sol.x[0]), float(sol.x[1])))

    xs = np.array([p[0] for p in img_coords])
    ys = np.array([p[1] for p in img_coords])
    _, true_mus, true_parities = evaluate_jacobian_and_parity(xs, ys, true_params)
    assert sorted(true_parities) == ["MINIMUM", "MINIMUM", "SADDLE", "SADDLE"]

    # Sort brightest-first just like Gaia GravLens components
    order = np.argsort(-np.abs(true_mus))
    xs, ys, true_mus = xs[order], ys[order], true_mus[order]

    z_d, z_s, true_h0 = 0.45, 2.10, 72.5
    true_ddt = time_delay_distance_mpc(z_d, z_s, h0=true_h0)
    true_phi = evaluate_fermat_potential(xs, ys, true_params)
    true_dt_ad = float(fermat_diff_to_days(true_phi[3] - true_phi[0], true_ddt))

    fit = fit_sie_shear_astrometry(
        xs,
        ys,
        image_fluxes=np.abs(true_mus) * 500.0,
        lens_pos_prior_arcsec=(true_params.lens_x_arcsec, true_params.lens_y_arcsec),
        lens_pos_sigma_arcsec=0.01,
        z_lens=z_d,
        z_source=z_s,
        h0_fiducial=70.0,
    )
    assert fit.astrometric_rms_mas < 1.0
    assert fit.params.theta_e_arcsec == pytest.approx(true_params.theta_e_arcsec, abs=0.03)
    assert sorted(fit.parities) == ["MINIMUM", "MINIMUM", "SADDLE", "SADDLE"]

    h0_rec, h0_err = infer_h0_from_delay(
        measured_delay_days=true_dt_ad,
        measured_delay_err_days=abs(true_dt_ad) * 0.05,
        delta_phi_arcsec2=fit.delta_fermat_vs_a_arcsec2["AD"],
        z_lens=z_d,
        z_source=z_s,
    )
    assert h0_rec == pytest.approx(true_h0, rel=0.05)
    assert h0_err > 0.0


def test_simultaneous_four_image_quad_gp_delay_recovery() -> None:
    """Verify simultaneous 4-image (A, B, C, D) coupled GP recovers all 3 delays under microlensing."""
    true_delays = {"AB": 14.0, "AC": 42.0, "AD": 76.0}
    lc = simulate_quad_lensed_lightcurve(
        true_delays_vs_a=true_delays,
        flux_ratios_vs_a={"B": 0.90, "C": 0.75, "D": 0.45},
        sigma_micro_by_image={"B": 0.35, "C": 0.08, "D": 0.15},
        n_epochs=52,
        baseline_days=1500.0,
        noise_fraction=0.05,
        seed=2026,
    )
    res = fit_multi_image_quad_drw(
        lc,
        delay_min_days=-140.0,
        delay_max_days=140.0,
        delay_grid_steps=141,
    )
    assert res.image_labels == ("A", "B", "C", "D")
    assert res.delta_bic > 25.0
    for pair_key, true_dt in true_delays.items():
        assert res.delays_vs_a_days[pair_key] == pytest.approx(true_dt, abs=5.5)
