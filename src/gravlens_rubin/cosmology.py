"""Hierarchical Bayesian (H_0, mu_{gamma'}) strong-lens time-delay cosmography engine.

Combines:
1. Exact Tessore & Metcalf (2015) Elliptical Power-Law + external shear Fermat curves Delta phi(gamma').
2. Analytical Sherman-Morrison rank-1 marginalization over DESI Legacy DR10 external convergence
   kappa_ext ~ N(mu_kappa, sigma_kappa^2) (preserving exact cosmology-free multi-delay ratios on quads!).
3. Gauss-Hermite propagation of spectroscopic and photometric (z_lens, z_source) uncertainties on D_{Delta t}.
4. Population hierarchical marginalization over galaxy power-law density slopes gamma'_i ~ N(mu_{gamma'}, sigma_{gamma'}^2)
   following Birrer et al. (2020, A&A 643, A165; TDCOSMO IV).
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.integrate import cumulative_trapezoid

from gravlens_rubin.lens_mass import (
    build_epl_fermat_slope_curve,
    fermat_diff_to_days,
    time_delay_distance_mpc,
)


@dataclass(frozen=True)
class LensCosmologyInput:
    """Complete astrometric, time-delay, redshift, and kappa_ext inputs for one strong lens."""

    lens_source_id: int
    name: str
    known_label: str
    image_labels: tuple[str, ...]
    image_x_arcsec: np.ndarray
    image_y_arcsec: np.ndarray
    image_fluxes: np.ndarray | None
    lens_pos_prior_arcsec: tuple[float, float] | None
    lens_pos_sigma_arcsec: float
    z_lens: float
    z_lens_sigma: float
    z_source: float
    z_source_sigma: float
    measured_delays_vs_a_days: dict[str, float]
    measured_delay_errs_days: dict[str, float]
    kappa_ext_mean: float
    kappa_ext_sigma: float
    in_h0_hierarchy: bool = True
    exclusion_reason: str = ""
    lens_q_light: float | None = None
    lens_pa_deg_eon: float | None = None
    quadrupole_sys_frac: float | None = None
    delay_cov_days2: np.ndarray | None = None


@dataclass(frozen=True)
class SingleLensH0Posterior:
    """Marginalized H_0 and gamma' posterior summary for an individual lens."""

    lens_source_id: int
    name: str
    known_label: str
    n_images: int
    n_delays: int
    in_h0_hierarchy: bool
    exclusion_reason: str
    theta_e_iso_arcsec: float
    astrom_rms_iso_mas: float
    kappa_ext_mean: float
    kappa_ext_sigma: float
    gamma_map: float
    gamma_std: float
    h0_grid: np.ndarray
    posterior_h0_epl_kappadr10: np.ndarray
    posterior_h0_sie_nokappa: np.ndarray
    h0_median: float
    h0_p16: float
    h0_p84: float
    h0_sie_nokappa_median: float
    h0_sie_nokappa_p16: float
    h0_sie_nokappa_p84: float


@dataclass(frozen=True)
class HierarchicalCosmologyResult:
    """Joint population posterior over (H_0, mu_{gamma'}) across the strong-lens sample."""

    h0_grid: np.ndarray
    mu_gamma_grid: np.ndarray
    log_post_2d_slacs_prior: np.ndarray
    log_post_2d_flat_prior: np.ndarray
    h0_marginal_slacs_prior: np.ndarray
    h0_marginal_flat_prior: np.ndarray
    h0_marginal_sie_nokappa: np.ndarray
    mu_gamma_marginal_slacs: np.ndarray
    mu_gamma_marginal_flat: np.ndarray
    h0_slacs_median: float
    h0_slacs_p16: float
    h0_slacs_p84: float
    h0_flat_median: float
    h0_flat_p16: float
    h0_flat_p84: float
    h0_sie_nokappa_median: float
    h0_sie_nokappa_p16: float
    h0_sie_nokappa_p84: float
    mu_gamma_slacs_median: float
    mu_gamma_slacs_std: float
    mu_gamma_flat_median: float
    mu_gamma_flat_std: float
    lens_posteriors: list[SingleLensH0Posterior]


def _normalize_pdf_1d(x: np.ndarray, log_p: np.ndarray) -> np.ndarray:
    finite = np.isfinite(log_p)
    if not np.any(finite):
        return np.ones_like(x) / max(float(np.trapezoid(np.ones_like(x), x)), 1e-12)
    shifted = np.where(finite, log_p - float(np.max(log_p[finite])), -700.0)
    p = np.exp(np.clip(shifted, -700.0, 0.0))
    norm = float(np.trapezoid(p, x))
    return p / norm if norm > 0 else np.ones_like(x) / float(np.ptp(x))


def _quantiles_from_pdf(
    x: np.ndarray,
    pdf: np.ndarray,
    qs: tuple[float, float, float] = (0.16, 0.50, 0.84),
) -> tuple[float, float, float]:
    cdf = cumulative_trapezoid(pdf, x, initial=0.0)
    if cdf[-1] <= 0.0 or not np.isfinite(cdf[-1]):
        return float("nan"), float("nan"), float("nan")
    cdf = cdf / cdf[-1]
    vals = np.interp(qs, cdf, x)
    return float(vals[0]), float(vals[1]), float(vals[2])


def _warn_if_boundary_mass(x: np.ndarray, pdf: np.ndarray, label: str, *, threshold: float = 0.01) -> None:
    """Warn if >threshold of the 1D posterior mass sits in the outermost 2% of the grid."""
    cdf = cumulative_trapezoid(pdf, x, initial=0.0)
    if cdf[-1] <= 0.0 or not np.isfinite(cdf[-1]):
        return
    cdf = cdf / cdf[-1]
    span = float(x[-1] - x[0])
    low_mass = float(np.interp(x[0] + 0.02 * span, x, cdf))
    high_mass = float(1.0 - np.interp(x[-1] - 0.02 * span, x, cdf))
    if low_mass > threshold or high_mass > threshold:
        warnings.warn(
            f"Posterior '{label}' has substantial boundary mass "
            f"(low 2%: {100.0 * low_mass:.2f}%, high 2%: {100.0 * high_mass:.2f}%) "
            f"on [{x[0]:.2f}, {x[-1]:.2f}]. Consider widening the grid.",
            RuntimeWarning,
            stacklevel=2,
        )


def _sample_ddt70_quadrature(
    z_lens: float,
    z_lens_sigma: float,
    z_source: float,
    z_source_sigma: float,
    *,
    omega_m: float = 0.30,
    omega_m_sigma: float = 0.0,
    n_gh: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Gauss-Hermite nodes and normalized weights for D_{Delta t}(H_0=70) over (z_lens, z_source, Omega_m)."""
    nodes_raw, weights_raw = np.polynomial.hermite.hermgauss(n_gh)
    std_nodes = np.sqrt(2.0) * nodes_raw
    std_weights = weights_raw / np.sqrt(np.pi)

    use_zd_quad = float(z_lens_sigma) >= 0.008
    use_zs_quad = float(z_source_sigma) >= 0.015
    use_om_quad = float(omega_m_sigma) >= 1e-4

    zd_pts = (float(z_lens) + float(z_lens_sigma) * std_nodes) if use_zd_quad else np.array([float(z_lens)])
    zd_wts = std_weights if use_zd_quad else np.array([1.0])

    zs_pts = (float(z_source) + float(z_source_sigma) * std_nodes) if use_zs_quad else np.array([float(z_source)])
    zs_wts = std_weights if use_zs_quad else np.array([1.0])

    if use_om_quad:
        om_nodes, om_wts_raw = np.polynomial.hermite.hermgauss(5)
        om_pts = np.clip(float(omega_m) + float(omega_m_sigma) * np.sqrt(2.0) * om_nodes, 0.15, 0.55)
        om_wts = om_wts_raw / np.sqrt(np.pi)
    else:
        om_pts = np.array([float(omega_m)])
        om_wts = np.array([1.0])

    ddt_list: list[float] = []
    wt_list: list[float] = []
    for zd_i, wz_d in zip(zd_pts, zd_wts, strict=True):
        zd_clip = float(np.clip(zd_i, 0.02, z_source - 0.05))
        for zs_j, wz_s in zip(zs_pts, zs_wts, strict=True):
            zs_clip = float(max(zs_j, zd_clip + 0.05))
            for om_k, wz_o in zip(om_pts, om_wts, strict=True):
                ddt_list.append(time_delay_distance_mpc(zd_clip, zs_clip, h0=70.0, omega_m=float(om_k)))
                wt_list.append(float(wz_d * wz_s * wz_o))

    w_arr = np.asarray(wt_list, dtype=np.float64)
    w_arr = w_arr / np.sum(w_arr)
    return np.asarray(ddt_list, dtype=np.float64), w_arr


def _rank1_kappa_marginal_loglike(
    dt_obs: np.ndarray,
    dt_err: np.ndarray,
    tau0_pred: np.ndarray,
    kappa_mean: float,
    kappa_sigma: float,
    *,
    dt_cov: np.ndarray | None = None,
) -> np.ndarray:
    """Exact closed-form log N(dt_obs | (1 - kappa_mean) tau0, Sigma_dt + kappa_sigma^2 tau0 tau0^T).

    Supports both diagonal `diag(dt_err^2)` and arbitrary positive-definite `(M, M)` delay
    covariance `dt_cov` (for correlated multi-image quad delays sharing a common reference image)
    via the Matrix Determinant Lemma and Sherman-Morrison-Woodbury identity.

    Shapes:
      dt_obs, dt_err: (M,)
      dt_cov: optional (M, M)
      tau0_pred: (..., M)
    Returns:
      log_like: (...)
    """
    resid = dt_obs - (1.0 - float(kappa_mean)) * tau0_pred  # (..., M)
    s2 = float(max(kappa_sigma, 0.0)) ** 2
    m_dim = int(dt_obs.shape[0])

    if dt_cov is not None and dt_cov.shape == (m_dim, m_dim) and m_dim > 1:
        cov = 0.5 * (np.asarray(dt_cov, dtype=np.float64) + np.asarray(dt_cov, dtype=np.float64).T)
        cov = cov + 1e-8 * np.eye(m_dim)
        sign, logdet_cov = np.linalg.slogdet(cov)
        if sign <= 0.0 or not np.isfinite(logdet_cov):
            cov = np.diag(np.maximum(dt_err**2, 1e-8))
            _, logdet_cov = np.linalg.slogdet(cov)
        inv_cov = np.linalg.inv(cov)
        v_r = np.einsum("ij,...j->...i", inv_cov, resid)
        quad_base = np.sum(resid * v_r, axis=-1)
        log_det_base = float(m_dim * np.log(2.0 * np.pi) + logdet_cov)

        if s2 <= 1e-12:
            return -0.5 * (log_det_base + quad_base)

        v_t = np.einsum("ij,...j->...i", inv_cov, tau0_pred)
        tau_norm2 = np.sum(tau0_pred * v_t, axis=-1)
        dot_rt = np.sum(resid * v_t, axis=-1)
        denom = np.maximum(1.0 + s2 * tau_norm2, 1e-12)
        quad_total = quad_base - (s2 * (dot_rt**2)) / denom
        log_det_total = log_det_base + np.log(denom)
        return -0.5 * (log_det_total + quad_total)

    inv_var = 1.0 / np.maximum(dt_err**2, 1e-8)  # (M,)
    quad_diag = np.sum((resid**2) * inv_var, axis=-1)
    log_det_diag = float(np.sum(np.log(2.0 * np.pi * np.maximum(dt_err**2, 1e-8))))

    if s2 <= 1e-12:
        return -0.5 * (log_det_diag + quad_diag)

    tau_norm2 = np.sum((tau0_pred**2) * inv_var, axis=-1)
    dot_rt = np.sum(resid * tau0_pred * inv_var, axis=-1)
    denom = 1.0 + s2 * tau_norm2
    quad_total = quad_diag - (s2 * (dot_rt**2)) / denom
    log_det_total = log_det_diag + np.log(denom)
    return -0.5 * (log_det_total + quad_total)


def evaluate_lens_likelihood_surface(
    lens: LensCosmologyInput,
    h0_grid: np.ndarray,
    gamma_grid: np.ndarray,
    *,
    omega_m: float = 0.30,
    omega_m_sigma: float = 0.0,
) -> dict[str, np.ndarray | float]:
    """Compute log L_i(H_0, gamma') marginalized over (kappa_ext, z_lens, z_source), plus naive SIE baseline."""
    curves = build_epl_fermat_slope_curve(
        lens.image_x_arcsec,
        lens.image_y_arcsec,
        gamma_grid,
        image_labels=lens.image_labels,
        image_fluxes=lens.image_fluxes,
        lens_pos_prior_arcsec=lens.lens_pos_prior_arcsec,
        lens_pos_sigma_arcsec=lens.lens_pos_sigma_arcsec,
        lens_q_prior=lens.lens_q_light,
        lens_pa_prior_deg=lens.lens_pa_deg_eon,
    )

    iso_idx = int(np.argmin(np.abs(gamma_grid - 2.0)))
    theta_e_iso = float(curves["theta_e"][iso_idx])
    rms_iso = float(curves["rms_mas"][iso_idx])

    pair_keys = [k for k in sorted(lens.measured_delays_vs_a_days.keys()) if k in curves]
    if not pair_keys:
        zeros_hg = np.zeros((len(h0_grid), len(gamma_grid)), dtype=np.float64)
        return {
            "log_like_hg": zeros_hg,
            "log_like_h0_sie_nokappa": np.zeros(len(h0_grid), dtype=np.float64),
            "theta_e_iso": theta_e_iso,
            "rms_iso_mas": rms_iso,
            "n_delays": 0,
        }

    dt_obs = np.array([float(lens.measured_delays_vs_a_days[k]) for k in pair_keys], dtype=np.float64)
    dt_err = np.array([float(lens.measured_delay_errs_days[k]) for k in pair_keys], dtype=np.float64)
    # dphi_gm has shape (G, M)
    dphi_gm = np.stack([np.asarray(curves[k], dtype=np.float64) for k in pair_keys], axis=-1)

    # For 2-image doubles, astrometry + lens centroid carry zero degrees of freedom on gamma';
    # only include pure data chi2_data (excluding regularization priors) for 3/4-image quads.
    if len(lens.image_x_arcsec) >= 3:
        chi2_g = np.asarray(curves.get("chi2_data", curves["chi2"]), dtype=np.float64)
        log_astrom_g = -0.5 * (chi2_g - float(np.min(chi2_g)))
    else:
        log_astrom_g = np.zeros(len(gamma_grid), dtype=np.float64)

    ddt_nodes, ddt_weights = _sample_ddt70_quadrature(
        lens.z_lens,
        lens.z_lens_sigma,
        lens.z_source,
        lens.z_source_sigma,
        omega_m=omega_m,
        omega_m_sigma=omega_m_sigma,
    )
    # Convert dphi_gm (G, M) and ddt_nodes (Q,) at H0=70 into days: shape (Q, G, M)
    dt70_qgm = np.stack([fermat_diff_to_days(dphi_gm, float(ddt_q)) for ddt_q in ddt_nodes], axis=0)
    h0_scale = (70.0 / np.asarray(h0_grid, dtype=np.float64))[:, None, None, None]  # (H, 1, 1, 1)
    # tau0_hqgm shape: (H, Q, G, M)
    tau0_hqgm = h0_scale * dt70_qgm[None, :, :, :]

    # For 2-image doubles, the lens centroid along A-B and 2D quadrupole (ellipticity + external shear)
    # are not overconstrained by 4 images, so:
    # 1. Deflector centroid uncertainty sigma_d induces delta(Delta phi_AB) = theta_AB * sigma_d (Kochanek 2002).
    # 2. Unconstrained 2D ellipticity/shear without pixel-level Einstein-ring modeling adds an irreducible
    #    fractional quadrupole variance (Witt, Mao & Keeton 2000; Kochanek 2002): ~12% when HST light-profile
    #    (q_light, PA) is measured on an early-type deflector, ~16% for ground-only doubles, or a custom
    #    quadrupole_sys_frac (e.g. 0.18 for inclined spiral-disk hosts), vs. 0% for 3/4-image quads.
    frac_lens_astrom = 0.0
    frac_quadrupole = 0.0
    if len(lens.image_x_arcsec) == 2:
        sep_ab = float(
            np.hypot(
                lens.image_x_arcsec[0] - lens.image_x_arcsec[1],
                lens.image_y_arcsec[0] - lens.image_y_arcsec[1],
            )
        )
        dphi_iso_abs = max(float(np.max(np.abs(dphi_gm[iso_idx]))), 0.05)
        frac_lens_astrom = float((sep_ab * float(lens.lens_pos_sigma_arcsec)) / dphi_iso_abs)
        if lens.quadrupole_sys_frac is not None and np.isfinite(lens.quadrupole_sys_frac):
            frac_quadrupole = float(max(lens.quadrupole_sys_frac, 0.0))
        else:
            has_hst_morph = lens.lens_q_light is not None and np.isfinite(lens.lens_q_light)
            frac_quadrupole = 0.12 if has_hst_morph else 0.16
    eff_scale_sigma = float(np.sqrt(lens.kappa_ext_sigma**2 + frac_lens_astrom**2 + frac_quadrupole**2))

    ll_hqg = _rank1_kappa_marginal_loglike(
        dt_obs,
        dt_err,
        tau0_hqgm,
        kappa_mean=lens.kappa_ext_mean,
        kappa_sigma=eff_scale_sigma,
        dt_cov=lens.delay_cov_days2,
    )  # (H, Q, G)

    # Quadrature marginalization over redshift nodes Q via log-sum-exp
    log_w = np.log(np.maximum(ddt_weights, 1e-30))[None, :, None]
    weighted = ll_hqg + log_w
    m_max = np.max(weighted, axis=1, keepdims=True)
    ll_hg = np.squeeze(m_max, axis=1) + np.log(np.sum(np.exp(weighted - m_max), axis=1))
    ll_hg = ll_hg + log_astrom_g[None, :]

    # Naive baseline: fixed gamma'=2.0, fixed z_lens/z_source nominal, kappa_ext = 0
    ddt70_nom = time_delay_distance_mpc(lens.z_lens, lens.z_source, h0=70.0, omega_m=omega_m)
    dt70_iso_m = np.asarray(fermat_diff_to_days(dphi_gm[iso_idx], ddt70_nom), dtype=np.float64)
    tau0_iso_hm = (70.0 / np.asarray(h0_grid, dtype=np.float64))[:, None] * dt70_iso_m[None, :]
    ll_h0_sie = _rank1_kappa_marginal_loglike(
        dt_obs,
        dt_err,
        tau0_iso_hm,
        kappa_mean=0.0,
        kappa_sigma=0.0,
        dt_cov=lens.delay_cov_days2,
    )

    return {
        "log_like_hg": ll_hg,
        "log_like_h0_sie_nokappa": ll_h0_sie,
        "theta_e_iso": theta_e_iso,
        "rms_iso_mas": rms_iso,
        "n_delays": len(pair_keys),
    }


def run_hierarchical_h0_inference(
    lenses: list[LensCosmologyInput],
    *,
    h0_min: float = 20.0,
    h0_max: float = 140.0,
    h0_steps: int = 241,
    gamma_min: float = 1.50,
    gamma_max: float = 2.50,
    gamma_steps: int = 41,
    mu_gamma_min: float = 1.50,
    mu_gamma_max: float = 2.50,
    mu_gamma_steps: int = 101,
    sigma_gamma_intrinsic: float = 0.10,
    slacs_mu_gamma_mean: float = 2.02,
    slacs_mu_gamma_sigma: float = 0.06,
    omega_m: float = 0.30,
    omega_m_sigma: float = 0.0,
) -> HierarchicalCosmologyResult:
    """Run individual and joint hierarchical Bayesian (H_0, mu_{gamma'}) inference across lenses."""
    h0_grid = np.linspace(h0_min, h0_max, h0_steps, dtype=np.float64)
    gamma_grid = np.linspace(gamma_min, gamma_max, gamma_steps, dtype=np.float64)
    mu_gamma_grid = np.linspace(mu_gamma_min, mu_gamma_max, mu_gamma_steps, dtype=np.float64)
    d_gamma = float(gamma_grid[1] - gamma_grid[0])

    # Precompute Gaussian population transition weights P(gamma'_i | mu_gamma) of shape (U, G)
    diff_ug = gamma_grid[None, :] - mu_gamma_grid[:, None]
    p_gamma_given_mu = np.exp(-0.5 * (diff_ug / float(sigma_gamma_intrinsic)) ** 2)
    p_gamma_given_mu = p_gamma_given_mu / np.maximum(np.sum(p_gamma_given_mu * d_gamma, axis=1, keepdims=True), 1e-30)
    log_p_ug = np.log(np.maximum(p_gamma_given_mu * d_gamma, 1e-300))  # (U, G)

    joint_log_like_hu = np.zeros((len(h0_grid), len(mu_gamma_grid)), dtype=np.float64)
    joint_log_sie_h = np.zeros(len(h0_grid), dtype=np.float64)
    single_posteriors: list[SingleLensH0Posterior] = []

    # Individual lens reference prior gamma'_i ~ N(slacs_mu_gamma_mean, sqrt(slacs_sigma^2 + sigma_int^2))
    sig_indiv = float(np.hypot(slacs_mu_gamma_sigma, sigma_gamma_intrinsic))
    log_prior_g_indiv = -0.5 * ((gamma_grid - float(slacs_mu_gamma_mean)) / sig_indiv) ** 2

    for lens in lenses:
        surf = evaluate_lens_likelihood_surface(
            lens, h0_grid, gamma_grid, omega_m=omega_m, omega_m_sigma=omega_m_sigma
        )
        ll_hg = np.asarray(surf["log_like_hg"], dtype=np.float64)  # (H, G)
        ll_sie_h = np.asarray(surf["log_like_h0_sie_nokappa"], dtype=np.float64)  # (H,)
        n_del = int(surf["n_delays"])

        # Individual lens posterior marginalized over gamma' under SLACS+intrinsic prior
        joint_indiv_hg = ll_hg + log_prior_g_indiv[None, :]
        max_h = np.max(joint_indiv_hg, axis=1, keepdims=True)
        log_h_indiv = np.squeeze(max_h, axis=1) + np.log(np.sum(np.exp(joint_indiv_hg - max_h) * d_gamma, axis=1))
        pdf_h_epl = _normalize_pdf_1d(h0_grid, log_h_indiv)
        pdf_h_sie = _normalize_pdf_1d(h0_grid, ll_sie_h)

        # Individual gamma' marginal (integrating over H0)
        dh = float(h0_grid[1] - h0_grid[0])
        max_g = np.max(joint_indiv_hg, axis=0, keepdims=True)
        log_g_indiv = np.squeeze(max_g, axis=0) + np.log(np.sum(np.exp(joint_indiv_hg - max_g) * dh, axis=0))
        pdf_g = _normalize_pdf_1d(gamma_grid, log_g_indiv)
        g_p16, g_med, g_p84 = _quantiles_from_pdf(gamma_grid, pdf_g)

        p16_epl, med_epl, p84_epl = _quantiles_from_pdf(h0_grid, pdf_h_epl)
        p16_sie, med_sie, p84_sie = _quantiles_from_pdf(h0_grid, pdf_h_sie)

        single_posteriors.append(
            SingleLensH0Posterior(
                lens_source_id=lens.lens_source_id,
                name=lens.name,
                known_label=lens.known_label,
                n_images=len(lens.image_labels),
                n_delays=n_del,
                in_h0_hierarchy=lens.in_h0_hierarchy,
                exclusion_reason=lens.exclusion_reason,
                theta_e_iso_arcsec=float(surf["theta_e_iso"]),
                astrom_rms_iso_mas=float(surf["rms_iso_mas"]),
                kappa_ext_mean=lens.kappa_ext_mean,
                kappa_ext_sigma=lens.kappa_ext_sigma,
                gamma_map=g_med,
                gamma_std=0.5 * (g_p84 - g_p16),
                h0_grid=h0_grid,
                posterior_h0_epl_kappadr10=pdf_h_epl,
                posterior_h0_sie_nokappa=pdf_h_sie,
                h0_median=med_epl,
                h0_p16=p16_epl,
                h0_p84=p84_epl,
                h0_sie_nokappa_median=med_sie,
                h0_sie_nokappa_p16=p16_sie,
                h0_sie_nokappa_p84=p84_sie,
            )
        )

        if lens.in_h0_hierarchy and n_del > 0:
            # Marginalize gamma'_i for each (H_0, mu_gamma): log sum_g exp(ll_hg[h, g] + log_p_ug[u, g])
            comb_hug = ll_hg[:, None, :] + log_p_ug[None, :, :]  # (H, U, G)
            c_max = np.max(comb_hug, axis=2, keepdims=True)
            ll_hu_i = np.squeeze(c_max, axis=2) + np.log(np.sum(np.exp(comb_hug - c_max), axis=2))
            joint_log_like_hu = joint_log_like_hu + ll_hu_i
            joint_log_sie_h = joint_log_sie_h + ll_sie_h

    log_slacs_u = -0.5 * ((mu_gamma_grid - float(slacs_mu_gamma_mean)) / float(slacs_mu_gamma_sigma)) ** 2
    log_post_slacs_hu = joint_log_like_hu + log_slacs_u[None, :]
    log_post_flat_hu = joint_log_like_hu.copy()

    du = float(mu_gamma_grid[1] - mu_gamma_grid[0])
    dh = float(h0_grid[1] - h0_grid[0])

    # Marginal H_0 posteriors
    m_s = np.max(log_post_slacs_hu, axis=1, keepdims=True)
    log_h_slacs = np.squeeze(m_s, axis=1) + np.log(np.sum(np.exp(log_post_slacs_hu - m_s) * du, axis=1))
    pdf_h_slacs = _normalize_pdf_1d(h0_grid, log_h_slacs)

    m_f = np.max(log_post_flat_hu, axis=1, keepdims=True)
    log_h_flat = np.squeeze(m_f, axis=1) + np.log(np.sum(np.exp(log_post_flat_hu - m_f) * du, axis=1))
    pdf_h_flat = _normalize_pdf_1d(h0_grid, log_h_flat)

    pdf_h_sie_joint = _normalize_pdf_1d(h0_grid, joint_log_sie_h)

    # Marginal mu_gamma posteriors
    mu_s = np.max(log_post_slacs_hu, axis=0, keepdims=True)
    log_u_slacs = np.squeeze(mu_s, axis=0) + np.log(np.sum(np.exp(log_post_slacs_hu - mu_s) * dh, axis=0))
    pdf_u_slacs = _normalize_pdf_1d(mu_gamma_grid, log_u_slacs)

    mu_f = np.max(log_post_flat_hu, axis=0, keepdims=True)
    log_u_flat = np.squeeze(mu_f, axis=0) + np.log(np.sum(np.exp(log_post_flat_hu - mu_f) * dh, axis=0))
    pdf_u_flat = _normalize_pdf_1d(mu_gamma_grid, log_u_flat)

    _warn_if_boundary_mass(h0_grid, pdf_h_slacs, "H0_slacs")
    _warn_if_boundary_mass(h0_grid, pdf_h_flat, "H0_flat")
    _warn_if_boundary_mass(mu_gamma_grid, pdf_u_slacs, "mu_gamma_slacs")
    _warn_if_boundary_mass(mu_gamma_grid, pdf_u_flat, "mu_gamma_flat")

    hs_16, hs_50, hs_84 = _quantiles_from_pdf(h0_grid, pdf_h_slacs)
    hf_16, hf_50, hf_84 = _quantiles_from_pdf(h0_grid, pdf_h_flat)
    hi_16, hi_50, hi_84 = _quantiles_from_pdf(h0_grid, pdf_h_sie_joint)
    us_16, us_50, us_84 = _quantiles_from_pdf(mu_gamma_grid, pdf_u_slacs)
    uf_16, uf_50, uf_84 = _quantiles_from_pdf(mu_gamma_grid, pdf_u_flat)

    return HierarchicalCosmologyResult(
        h0_grid=h0_grid,
        mu_gamma_grid=mu_gamma_grid,
        log_post_2d_slacs_prior=log_post_slacs_hu - float(np.max(log_post_slacs_hu)),
        log_post_2d_flat_prior=log_post_flat_hu - float(np.max(log_post_flat_hu)),
        h0_marginal_slacs_prior=pdf_h_slacs,
        h0_marginal_flat_prior=pdf_h_flat,
        h0_marginal_sie_nokappa=pdf_h_sie_joint,
        mu_gamma_marginal_slacs=pdf_u_slacs,
        mu_gamma_marginal_flat=pdf_u_flat,
        h0_slacs_median=hs_50,
        h0_slacs_p16=hs_16,
        h0_slacs_p84=hs_84,
        h0_flat_median=hf_50,
        h0_flat_p16=hf_16,
        h0_flat_p84=hf_84,
        h0_sie_nokappa_median=hi_50,
        h0_sie_nokappa_p16=hi_16,
        h0_sie_nokappa_p84=hi_84,
        mu_gamma_slacs_median=us_50,
        mu_gamma_slacs_std=0.5 * (us_84 - us_16),
        mu_gamma_flat_median=uf_50,
        mu_gamma_flat_std=0.5 * (uf_84 - uf_16),
        lens_posteriors=single_posteriors,
    )
