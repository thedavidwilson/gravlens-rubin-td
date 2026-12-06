"""Deterministic unit tests for Tessore-Metcalf EPL, DR10 kappa_ext, and hierarchical H_0 inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gravlens_rubin.cosmology import LensCosmologyInput, run_hierarchical_h0_inference
from gravlens_rubin.lens_environment import calibrate_kappa_ext_catalog
from gravlens_rubin.lens_mass import (
    EPLLensParameters,
    epl_convergence,
    epl_shear_deflection_and_potential,
    evaluate_epl_fermat_potential,
    fermat_diff_to_days,
    fit_epl_shear_astrometry,
    infer_h0_from_delay,
    sie_shear_deflection_and_potential,
    time_delay_distance_mpc,
)


def _find_synthetic_epl_images(params: EPLLensParameters, *, max_images: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Solve theta - alpha(theta) = beta from multi-angle polar seeds around the Einstein ring."""
    from scipy import optimize

    def _lens_eq(xy: np.ndarray) -> np.ndarray:
        ax, ay, _ = epl_shear_deflection_and_potential(
            xy[0],
            xy[1],
            theta_e_arcsec=params.theta_e_arcsec,
            axis_ratio_q=params.axis_ratio_q,
            pa_deg_eon=params.pa_deg_eon,
            gamma_slope=params.gamma_slope,
            gamma1=params.gamma1,
            gamma2=params.gamma2,
            lens_x_arcsec=params.lens_x_arcsec,
            lens_y_arcsec=params.lens_y_arcsec,
        )
        return np.array([xy[0] - ax - params.source_x_arcsec, xy[1] - ay - params.source_y_arcsec])

    roots: list[np.ndarray] = []
    for r_fac in (0.45, 0.95, 1.35):
        for ang in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
            seed = np.array(
                [
                    params.lens_x_arcsec + r_fac * params.theta_e_arcsec * np.cos(ang),
                    params.lens_y_arcsec + r_fac * params.theta_e_arcsec * np.sin(ang),
                ]
            )
            sol = optimize.root(_lens_eq, seed, method="hybr", tol=1e-12)
            if sol.success and np.linalg.norm(_lens_eq(sol.x)) < 1e-9:
                r_c = np.hypot(sol.x[0] - params.lens_x_arcsec, sol.x[1] - params.lens_y_arcsec)
                if r_c > 0.08 and all(np.linalg.norm(sol.x - prev) > 0.05 for prev in roots):
                    roots.append(sol.x.copy())
    roots.sort(key=lambda xy: -np.hypot(xy[0] - params.lens_x_arcsec, xy[1] - params.lens_y_arcsec))
    roots = roots[:max_images]
    arr = np.asarray(roots, dtype=np.float64)
    return arr[:, 0], arr[:, 1]


def test_epl_reduces_to_sie_and_satisfies_potential_poisson_pdes() -> None:
    x_pts = np.array([0.85, -0.62, 0.31, -0.94])
    y_pts = np.array([-0.41, 0.77, 0.92, -0.53])

    ax_sie, ay_sie, psi_sie = sie_shear_deflection_and_potential(
        x_pts,
        y_pts,
        theta_e_arcsec=1.15,
        axis_ratio_q=0.64,
        pa_deg_eon=37.0,
        gamma1=0.06,
        gamma2=-0.04,
        lens_x_arcsec=0.05,
        lens_y_arcsec=-0.03,
        core_soft_arcsec=1e-10,
    )
    ax_epl, ay_epl, psi_epl = epl_shear_deflection_and_potential(
        x_pts,
        y_pts,
        theta_e_arcsec=1.15,
        axis_ratio_q=0.64,
        pa_deg_eon=37.0,
        gamma_slope=2.0,
        gamma1=0.06,
        gamma2=-0.04,
        lens_x_arcsec=0.05,
        lens_y_arcsec=-0.03,
        core_soft_arcsec=1e-10,
    )
    np.testing.assert_allclose(ax_epl, ax_sie, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ay_epl, ay_sie, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(psi_epl, psi_sie, rtol=1e-9, atol=1e-9)

    eps = 1e-6
    for slope in (1.78, 2.22):
        kw = {
            "theta_e_arcsec": 1.08,
            "axis_ratio_q": 0.61,
            "pa_deg_eon": 122.0,
            "gamma_slope": slope,
            "gamma1": -0.05,
            "gamma2": 0.08,
            "lens_x_arcsec": -0.04,
            "lens_y_arcsec": 0.06,
        }
        ax0, ay0, _ = epl_shear_deflection_and_potential(x_pts, y_pts, **kw)
        ax_xp, ay_xp, psi_xp = epl_shear_deflection_and_potential(x_pts + eps, y_pts, **kw)
        ax_xm, ay_xm, psi_xm = epl_shear_deflection_and_potential(x_pts - eps, y_pts, **kw)
        ax_yp, ay_yp, psi_yp = epl_shear_deflection_and_potential(x_pts, y_pts + eps, **kw)
        ax_ym, ay_ym, psi_ym = epl_shear_deflection_and_potential(x_pts, y_pts - eps, **kw)

        grad_x = (psi_xp - psi_xm) / (2.0 * eps)
        grad_y = (psi_yp - psi_ym) / (2.0 * eps)
        curl = (ay_xp - ay_xm) / (2.0 * eps) - (ax_yp - ax_ym) / (2.0 * eps)
        lap_half = 0.5 * ((ax_xp - ax_xm) / (2.0 * eps) + (ay_yp - ay_ym) / (2.0 * eps))
        kap = epl_convergence(
            x_pts,
            y_pts,
            theta_e_arcsec=1.08,
            axis_ratio_q=0.61,
            pa_deg_eon=122.0,
            gamma_slope=slope,
            lens_x_arcsec=-0.04,
            lens_y_arcsec=0.06,
        )
        np.testing.assert_allclose(grad_x, ax0, atol=1e-7)
        np.testing.assert_allclose(grad_y, ay0, atol=1e-7)
        np.testing.assert_allclose(curl, 0.0, atol=1e-7)
        np.testing.assert_allclose(lap_half, kap, atol=1e-7)


def test_epl_double_inversion_and_mass_sheet_h0_scaling() -> None:
    true_params = EPLLensParameters(
        theta_e_arcsec=0.88,
        axis_ratio_q=0.90,
        pa_deg_eon=30.0,
        gamma_slope=2.10,
        gamma1=0.0,
        gamma2=0.0,
        lens_x_arcsec=0.0,
        lens_y_arcsec=0.0,
        source_x_arcsec=0.22,
        source_y_arcsec=0.14,
        kappa_ext=0.08,
    )
    x_img, y_img = _find_synthetic_epl_images(true_params, max_images=2)
    assert len(x_img) == 2

    from gravlens_rubin.lens_mass import evaluate_epl_jacobian_and_parity

    _, mus_true, par_true = evaluate_epl_jacobian_and_parity(x_img, y_img, true_params)
    phi_true = evaluate_epl_fermat_potential(x_img, y_img, true_params)
    ddt_true = time_delay_distance_mpc(0.55, 1.60, h0=71.5)
    dt_ab_true = float(fermat_diff_to_days(phi_true[1] - phi_true[0], ddt_true))

    fit = fit_epl_shear_astrometry(
        x_img,
        y_img,
        image_labels=("A", "B"),
        image_fluxes=np.abs(mus_true) * 100.0,
        gamma_slope=2.10,
        lens_pos_prior_arcsec=(0.0, 0.0),
        lens_pos_sigma_arcsec=0.03,
        kappa_ext=0.0,
    )
    assert fit.parities == tuple(par_true)
    assert fit.astrometric_rms_mas < 1.5

    h0_rec, _ = infer_h0_from_delay(
        dt_ab_true,
        1.5,
        fit.delta_fermat_vs_a_arcsec2["AB"],
        0.55,
        1.60,
        kappa_ext=0.08,
    )
    assert abs(h0_rec - 71.5) < 2.5


def test_legacy_dr10_kappa_ext_overdensity_calibration() -> None:
    rng = np.random.default_rng(42)
    sightlines: list[dict[str, object]] = []
    tractor_by_id: dict[int, pd.DataFrame] = {}

    # 6 uniform control fields (~26 resolved galaxies each in 120")
    for idx in range(6):
        cid = 800 + idx
        sightlines.append({"lens_source_id": cid, "name": f"CTRL_{idx}", "ra_deg": 40.0 + idx, "dec_deg": -25.0, "is_control": True})
        n_g = 26
        r_arc = np.sqrt(rng.uniform(5.0**2, 118.0**2, size=n_g))
        ang = rng.uniform(0.0, 2.0 * np.pi, size=n_g)
        ra = (40.0 + idx) + (r_arc * np.cos(ang)) / (3600.0 * np.cos(np.deg2rad(-25.0)))
        dec = -25.0 + (r_arc * np.sin(ang)) / 3600.0
        flux_z = 10.0 ** ((22.5 - rng.uniform(19.6, 21.3, size=n_g)) / 2.5)
        tractor_by_id[cid] = pd.DataFrame(
            {
                "ra": ra,
                "dec": dec,
                "type": ["DEV"] * n_g,
                "flux_z": flux_z,
                "mw_transmission_z": np.ones(n_g),
                "flux_ivar_z": np.full(n_g, 100.0),
            }
        )

    # 1 rich galaxy-group lens field (58 galaxies including luminous group members at 8"-28")
    lid = 999
    sightlines.append({"lens_source_id": lid, "name": "GROUP_QUAD", "ra_deg": 173.67, "dec_deg": -21.06, "is_control": False})
    r_grp = np.concatenate([np.linspace(8.0, 28.0, 14), np.sqrt(rng.uniform(25.0**2, 115.0**2, size=44))])
    ang_g = rng.uniform(0.0, 2.0 * np.pi, size=len(r_grp))
    mags_g = np.concatenate([np.full(14, 18.4), rng.uniform(19.4, 21.2, size=44)])
    tractor_by_id[lid] = pd.DataFrame(
        {
            "ra": 173.67 + (r_grp * np.cos(ang_g)) / (3600.0 * np.cos(np.deg2rad(-21.06))),
            "dec": -21.06 + (r_grp * np.sin(ang_g)) / 3600.0,
            "type": ["SER"] * len(r_grp),
            "flux_z": 10.0 ** ((22.5 - mags_g) / 2.5),
            "mw_transmission_z": np.ones(len(r_grp)),
            "flux_ivar_z": np.full(len(r_grp), 150.0),
        }
    )

    calibrated = calibrate_kappa_ext_catalog(sightlines, tractor_by_id)
    ctrl_k = [c.kappa_ext_mean for c in calibrated if c.is_control]
    grp = next(c for c in calibrated if c.lens_source_id == lid)

    assert abs(float(np.median(ctrl_k))) < 0.015
    assert grp.kappa_ext_mean > 0.065
    assert grp.environment_class == "STRONG_GROUP_OVERDENSITY"


def test_hierarchical_h0_recovery_on_synthetic_quad_and_double() -> None:
    true_h0 = 71.0
    true_gamma = 2.04

    # Lens 1: 4-image quad in an overdense group (kappa_ext = +0.12)
    quad_p = EPLLensParameters(1.15, 0.74, 40.0, true_gamma, 0.08, -0.04, 0.0, 0.0, 0.06, 0.03, kappa_ext=0.12)
    xq, yq = _find_synthetic_epl_images(quad_p, max_images=4)
    assert len(xq) == 4
    from gravlens_rubin.lens_mass import evaluate_epl_jacobian_and_parity

    _, mu_q, _ = evaluate_epl_jacobian_and_parity(xq, yq, quad_p)
    phi_q = evaluate_epl_fermat_potential(xq, yq, quad_p)
    ddt_q = time_delay_distance_mpc(0.50, 2.40, h0=true_h0)
    lbl_q = ("A", "B", "C", "D")
    delays_q = {f"A{lbl_q[i]}": float(fermat_diff_to_days(phi_q[i] - phi_q[0], ddt_q)) for i in range(1, 4)}
    errs_q = {"AB": 1.2, "AC": 1.2, "AD": 1.6}

    # Lens 2: 2-image double in a near-mean field (kappa_ext = +0.02)
    dbl_p = EPLLensParameters(0.85, 0.88, 110.0, true_gamma, 0.0, 0.0, 0.0, 0.0, -0.18, 0.16, kappa_ext=0.02)
    xd, yd = _find_synthetic_epl_images(dbl_p, max_images=2)
    _, mu_d, _ = evaluate_epl_jacobian_and_parity(xd, yd, dbl_p)
    phi_d = evaluate_epl_fermat_potential(xd, yd, dbl_p)
    ddt_d = time_delay_distance_mpc(0.58, 1.52, h0=true_h0)
    delays_d = {"AB": float(fermat_diff_to_days(phi_d[1] - phi_d[0], ddt_d))}
    errs_d = {"AB": 2.5}

    inputs = [
        LensCosmologyInput(
            lens_source_id=1,
            name="SYN_QUAD",
            known_label="SYN_QUAD",
            image_labels=lbl_q,
            image_x_arcsec=xq,
            image_y_arcsec=yq,
            image_fluxes=np.abs(mu_q) * 200.0,
            lens_pos_prior_arcsec=(0.0, 0.0),
            lens_pos_sigma_arcsec=0.03,
            z_lens=0.50,
            z_lens_sigma=0.002,
            z_source=2.40,
            z_source_sigma=0.002,
            measured_delays_vs_a_days=delays_q,
            measured_delay_errs_days=errs_q,
            kappa_ext_mean=0.12,
            kappa_ext_sigma=0.025,
            in_h0_hierarchy=True,
        ),
        LensCosmologyInput(
            lens_source_id=2,
            name="SYN_DBL",
            known_label="SYN_DBL",
            image_labels=("A", "B"),
            image_x_arcsec=xd,
            image_y_arcsec=yd,
            image_fluxes=np.abs(mu_d) * 200.0,
            lens_pos_prior_arcsec=(0.0, 0.0),
            lens_pos_sigma_arcsec=0.03,
            z_lens=0.58,
            z_lens_sigma=0.002,
            z_source=1.52,
            z_source_sigma=0.002,
            measured_delays_vs_a_days=delays_d,
            measured_delay_errs_days=errs_d,
            kappa_ext_mean=0.02,
            kappa_ext_sigma=0.025,
            in_h0_hierarchy=True,
        ),
    ]

    res = run_hierarchical_h0_inference(inputs, gamma_steps=13, mu_gamma_steps=21)
    # EPL + kappa_ext recovers true H0 = 71.0 within 1.5 sigma, whereas naive SIE (kappa_ext=0) is biased upward
    assert abs(res.h0_slacs_median - true_h0) < 4.0
    assert res.h0_sie_nokappa_median > res.h0_slacs_median + 3.0


def test_hst_ellipticity_prior_and_double_quadrupole_systematic_floor() -> None:
    """Verify HST (q_light, PA) prior shifts double-lens mass axis ratio and broadens 2-image H0 variance."""
    true_p = EPLLensParameters(
        theta_e_arcsec=0.92,
        axis_ratio_q=0.62,
        pa_deg_eon=65.0,
        gamma_slope=2.0,
        gamma1=0.0,
        gamma2=0.0,
        lens_x_arcsec=0.0,
        lens_y_arcsec=0.0,
        source_x_arcsec=0.34,
        source_y_arcsec=0.08,
        kappa_ext=0.0,
    )
    xd, yd = _find_synthetic_epl_images(true_p, max_images=2)
    assert len(xd) == 2

    fit_circ = fit_epl_shear_astrometry(
        xd,
        yd,
        image_labels=("A", "B"),
        gamma_slope=2.0,
        lens_pos_prior_arcsec=(0.0, 0.0),
        lens_pos_sigma_arcsec=0.02,
    )
    fit_hst = fit_epl_shear_astrometry(
        xd,
        yd,
        image_labels=("A", "B"),
        gamma_slope=2.0,
        lens_pos_prior_arcsec=(0.0, 0.0),
        lens_pos_sigma_arcsec=0.02,
        lens_q_prior=0.45,
        lens_pa_prior_deg=65.0,
    )
    assert fit_hst.astrometric_rms_mas < 1.5
    # HST elliptical light prior pulls mass axis ratio q lower than the circular-default prior
    assert fit_hst.params.axis_ratio_q < fit_circ.params.axis_ratio_q - 0.08

    phi_true = evaluate_epl_fermat_potential(xd, yd, true_p)
    ddt70 = time_delay_distance_mpc(0.55, 1.55, h0=70.0)
    dt_ab = float(fermat_diff_to_days(phi_true[1] - phi_true[0], ddt70))

    base_kw = dict(
        lens_source_id=77,
        name="HST_DBL",
        known_label="HST_DBL",
        image_labels=("A", "B"),
        image_x_arcsec=xd,
        image_y_arcsec=yd,
        image_fluxes=None,
        lens_pos_prior_arcsec=(0.0, 0.0),
        lens_pos_sigma_arcsec=0.02,
        z_lens=0.55,
        z_lens_sigma=0.002,
        z_source=1.55,
        z_source_sigma=0.002,
        measured_delays_vs_a_days={"AB": dt_ab},
        measured_delay_errs_days={"AB": 1.0},
        kappa_ext_mean=0.0,
        kappa_ext_sigma=0.02,
        lens_q_light=0.45,
        lens_pa_deg_eon=65.0,
    )
    res_zero = run_hierarchical_h0_inference([LensCosmologyInput(**base_kw, quadrupole_sys_frac=0.0)], gamma_steps=9, mu_gamma_steps=11)
    res_sys = run_hierarchical_h0_inference([LensCosmologyInput(**base_kw, quadrupole_sys_frac=0.16)], gamma_steps=9, mu_gamma_steps=11)
    width_zero = res_zero.h0_slacs_p84 - res_zero.h0_slacs_p16
    width_sys = res_sys.h0_slacs_p84 - res_sys.h0_slacs_p16
    assert width_sys > width_zero + 3.0
