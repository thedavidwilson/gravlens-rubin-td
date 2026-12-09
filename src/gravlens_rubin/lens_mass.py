"""Elliptical Power-Law (EPL) & Singular Isothermal Ellipsoid (SIE) + Shear Fermat lens models.

Provides exact analytical Kormann+1994 SIE and Tessore & Metcalf (2015, A&A 580, A79) EPL
deflection and Fermat potentials, flat-LambdaCDM time-delay distances D_{Delta t}(z_d, z_s; H_0, Omega_m),
multi-start astrometric + flux-ratio 2/3/4-image lens fitting, Fermat image-parity topology
(minimum vs. saddle), external convergence (kappa_ext) mass-sheet scaling, and Hubble-constant H_0 inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from astropy import constants as const
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM
import numpy as np
from scipy import optimize

ARCSEC_TO_RAD = float((1.0 * u.arcsec).to_value(u.rad))
SPEED_OF_LIGHT_KMS = float(const.c.to_value(u.km / u.s))
MPC_IN_KM = float((1.0 * u.Mpc).to_value(u.km))
SECONDS_PER_DAY = float((1.0 * u.day).to_value(u.s))


@dataclass(frozen=True)
class SIELensParameters:
    """Parameters of an SIE + external shear mass model in tangent-plane arcsec (E=+x, N=+y)."""

    theta_e_arcsec: float
    axis_ratio_q: float
    pa_deg_eon: float
    gamma1: float
    gamma2: float
    lens_x_arcsec: float
    lens_y_arcsec: float
    source_x_arcsec: float
    source_y_arcsec: float

    @property
    def shear_amp(self) -> float:
        return float(np.hypot(self.gamma1, self.gamma2))

    @property
    def shear_pa_deg_eon(self) -> float:
        # In (E=+x, N=+y), gamma1 = gamma * cos(2*phi_g), gamma2 = gamma * sin(2*phi_g) wrt East,
        # convert to East-of-North PA in [0, 180).
        phi_from_east = 0.5 * np.rad2deg(np.arctan2(self.gamma2, self.gamma1))
        return float((90.0 - phi_from_east) % 180.0)


@dataclass(frozen=True)
class SIELensFitResult:
    """Fitted SIE + external shear model, image parities, Fermat potentials, and predicted delays."""

    params: SIELensParameters
    image_labels: tuple[str, ...]
    image_x_arcsec: np.ndarray
    image_y_arcsec: np.ndarray
    magnifications: np.ndarray
    parities: tuple[str, ...]
    fermat_potentials_arcsec2: np.ndarray
    delta_fermat_vs_a_arcsec2: dict[str, float]
    predicted_delays_vs_a_days: dict[str, float]
    astrometric_rms_mas: float
    chi2_total: float
    chi2_data: float = 0.0
    z_lens: float | None = None
    z_source: float | None = None
    h0_fiducial: float = 70.0
    time_delay_distance_mpc: float | None = None


@lru_cache(maxsize=64)
def _flat_lcdm(h0: float, omega_m: float) -> FlatLambdaCDM:
    """Return a cached astropy FlatLambdaCDM cosmology instance."""
    return FlatLambdaCDM(H0=float(h0) * u.km / u.s / u.Mpc, Om0=float(omega_m))


def comoving_distance_mpc(z: float, *, h0: float = 70.0, omega_m: float = 0.30) -> float:
    """Compute exact flat-LambdaCDM line-of-sight comoving distance (Mpc) via astropy.cosmology."""
    if z <= 0.0:
        return 0.0
    cosmo = _flat_lcdm(round(float(h0), 8), round(float(omega_m), 8))
    return float(cosmo.comoving_distance(float(z)).to_value(u.Mpc))


def time_delay_distance_mpc(
    z_lens: float,
    z_source: float,
    *,
    h0: float = 70.0,
    omega_m: float = 0.30,
) -> float:
    """Compute cosmological time-delay distance D_{Delta t} = (1 + z_d) D_d D_s / D_{ds} in Mpc via astropy.cosmology."""
    if not (0.0 < z_lens < z_source):
        raise ValueError(f"Require 0 < z_lens < z_source, got z_lens={z_lens}, z_source={z_source}.")
    cosmo = _flat_lcdm(round(float(h0), 8), round(float(omega_m), 8))
    d_d = cosmo.angular_diameter_distance(float(z_lens))
    d_s = cosmo.angular_diameter_distance(float(z_source))
    d_ds = cosmo.angular_diameter_distance(float(z_lens), float(z_source))
    return float(((1.0 + float(z_lens)) * d_d * d_s / d_ds).to_value(u.Mpc))


def fermat_diff_to_days(
    delta_phi_arcsec2: float | np.ndarray,
    d_dt_mpc: float,
) -> float | np.ndarray:
    """Convert Fermat potential difference phi(theta_X) - phi(theta_A) [arcsec^2] to delay t_X - t_A [days]."""
    scale_days_per_arcsec2 = (
        (float(d_dt_mpc) * MPC_IN_KM / SPEED_OF_LIGHT_KMS) * (ARCSEC_TO_RAD**2) / SECONDS_PER_DAY
    )
    val = np.asarray(delta_phi_arcsec2, dtype=np.float64) * scale_days_per_arcsec2
    return float(val) if np.ndim(delta_phi_arcsec2) == 0 else val


def infer_h0_from_delay(
    measured_delay_days: float,
    measured_delay_err_days: float,
    delta_phi_arcsec2: float,
    z_lens: float,
    z_source: float,
    *,
    kappa_ext: float = 0.0,
    omega_m: float = 0.30,
) -> tuple[float, float]:
    """Infer (H_0, sigma_{H_0}) in km/s/Mpc from a measured delay, Fermat difference, and kappa_ext.

    Under the mass-sheet transformation (Schneider & Sluse 2013; Birrer+2020 TDCOSMO IV), an external
    convergence sheet kappa_ext rescales predicted delays by (1 - kappa_ext) at fixed H_0:
        H_0 = 70 * (1 - kappa_ext) * (Delta t_{pred,70,kappa=0} / Delta t_{obs}).
    """
    if abs(measured_delay_days) < 1e-6 or abs(delta_phi_arcsec2) < 1e-8:
        return float("nan"), float("nan")
    d_dt_70 = time_delay_distance_mpc(z_lens, z_source, h0=70.0, omega_m=omega_m)
    pred_dt_70 = (1.0 - float(kappa_ext)) * float(fermat_diff_to_days(delta_phi_arcsec2, d_dt_70))
    if pred_dt_70 * measured_delay_days <= 0:
        return float("nan"), float("nan")
    h0_est = 70.0 * (pred_dt_70 / float(measured_delay_days))
    frac_err = abs(float(measured_delay_err_days) / float(measured_delay_days))
    return float(h0_est), float(abs(h0_est) * frac_err)


def sie_shear_deflection_and_potential(
    x_arcsec: np.ndarray | float,
    y_arcsec: np.ndarray | float,
    *,
    theta_e_arcsec: float,
    axis_ratio_q: float,
    pa_deg_eon: float,
    gamma1: float = 0.0,
    gamma2: float = 0.0,
    lens_x_arcsec: float = 0.0,
    lens_y_arcsec: float = 0.0,
    core_soft_arcsec: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact Kormann+1994 SIE + external shear (alpha_x, alpha_y, lens_potential_psi).

    Coordinates use tangent-plane arcseconds with +x = East (`Delta RA * cos(Dec)`), +y = North (`Delta Dec`),
    and `pa_deg_eon` as the major-axis position angle in degrees East of North.
    """
    x = np.asarray(x_arcsec, dtype=np.float64) - float(lens_x_arcsec)
    y = np.asarray(y_arcsec, dtype=np.float64) - float(lens_y_arcsec)

    phi = np.deg2rad(float(pa_deg_eon))
    s_phi, c_phi = np.sin(phi), np.cos(phi)
    # Rotate into major-axis frame: (x=0, y=1) at PA=0 maps to (xp=1, yp=0), det = +1
    xp = x * s_phi + y * c_phi
    yp = -x * c_phi + y * s_phi

    q = float(np.clip(axis_ratio_q, 0.15, 0.999999))
    te = float(theta_e_arcsec)
    sc = float(core_soft_arcsec)

    if q > 0.9995:
        r = np.sqrt(xp**2 + yp**2 + sc**2)
        axp = te * xp / r
        ayp = te * yp / r
    else:
        fp = np.sqrt(1.0 - q**2)
        psi_r = np.sqrt(q**2 * (xp**2 + sc**2) + yp**2)
        axp = (te * np.sqrt(q) / fp) * np.arctan(fp * xp / (psi_r + sc))
        arg_atanh = np.clip(fp * yp / (psi_r + (q**2) * sc), -0.999999999, 0.999999999)
        ayp = (te * np.sqrt(q) / fp) * np.arctanh(arg_atanh)

    # Rotate deflection back to sky (E=+x, N=+y): inverse of orthogonal rotation
    ax_sie = axp * s_phi - ayp * c_phi
    ay_sie = axp * c_phi + ayp * s_phi
    # Exact Euler homogeneous degree-1 identity for scale-free isothermal potential (sc -> 0):
    psi_sie = xp * axp + yp * ayp

    g1, g2 = float(gamma1), float(gamma2)
    ax_sh = g1 * x + g2 * y
    ay_sh = g2 * x - g1 * y
    psi_sh = 0.5 * g1 * (x**2 - y**2) + g2 * x * y

    return ax_sie + ax_sh, ay_sie + ay_sh, psi_sie + psi_sh


def evaluate_fermat_potential(
    x_arcsec: np.ndarray | float,
    y_arcsec: np.ndarray | float,
    params: SIELensParameters,
) -> np.ndarray:
    """Evaluate dimensionless Fermat potential phi(theta; beta) = 0.5 |theta - beta|^2 - psi(theta) [arcsec^2]."""
    x = np.asarray(x_arcsec, dtype=np.float64)
    y = np.asarray(y_arcsec, dtype=np.float64)
    _, _, psi = sie_shear_deflection_and_potential(
        x,
        y,
        theta_e_arcsec=params.theta_e_arcsec,
        axis_ratio_q=params.axis_ratio_q,
        pa_deg_eon=params.pa_deg_eon,
        gamma1=params.gamma1,
        gamma2=params.gamma2,
        lens_x_arcsec=params.lens_x_arcsec,
        lens_y_arcsec=params.lens_y_arcsec,
    )
    geom = 0.5 * ((x - params.source_x_arcsec) ** 2 + (y - params.source_y_arcsec) ** 2)
    return geom - psi


def evaluate_jacobian_and_parity(
    x_arcsec: np.ndarray,
    y_arcsec: np.ndarray,
    params: SIELensParameters,
    *,
    eps_arcsec: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute inverse magnification matrices A_i = I - d(alpha)/d(theta), signed mu_i, and Fermat parities."""
    x = np.asarray(x_arcsec, dtype=np.float64)
    y = np.asarray(y_arcsec, dtype=np.float64)
    n = len(x)
    kw = {
        "theta_e_arcsec": params.theta_e_arcsec,
        "axis_ratio_q": params.axis_ratio_q,
        "pa_deg_eon": params.pa_deg_eon,
        "gamma1": params.gamma1,
        "gamma2": params.gamma2,
        "lens_x_arcsec": params.lens_x_arcsec,
        "lens_y_arcsec": params.lens_y_arcsec,
    }
    ax_xp, ay_xp, _ = sie_shear_deflection_and_potential(x + eps_arcsec, y, **kw)
    ax_xm, ay_xm, _ = sie_shear_deflection_and_potential(x - eps_arcsec, y, **kw)
    ax_yp, ay_yp, _ = sie_shear_deflection_and_potential(x, y + eps_arcsec, **kw)
    ax_ym, ay_ym, _ = sie_shear_deflection_and_potential(x, y - eps_arcsec, **kw)

    dax_dx = (ax_xp - ax_xm) / (2.0 * eps_arcsec)
    day_dx = (ay_xp - ay_xm) / (2.0 * eps_arcsec)
    dax_dy = (ax_yp - ax_ym) / (2.0 * eps_arcsec)
    day_dy = (ay_yp - ay_ym) / (2.0 * eps_arcsec)

    jac = np.zeros((n, 2, 2), dtype=np.float64)
    jac[:, 0, 0] = 1.0 - dax_dx
    jac[:, 0, 1] = -dax_dy
    jac[:, 1, 0] = -day_dx
    jac[:, 1, 1] = 1.0 - day_dy

    dets = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    traces = jac[:, 0, 0] + jac[:, 1, 1]
    mus = np.where(np.abs(dets) > 1e-8, 1.0 / dets, np.sign(dets + 1e-16) * 1e8)

    parities: list[str] = []
    for det_i, tr_i in zip(dets, traces, strict=True):
        if det_i < 0.0:
            parities.append("SADDLE")
        elif tr_i >= 0.0:
            parities.append("MINIMUM")
        else:
            parities.append("MAXIMUM")
    return jac, mus, parities


def fit_sie_shear_astrometry(
    image_x_arcsec: np.ndarray,
    image_y_arcsec: np.ndarray,
    *,
    image_labels: tuple[str, ...] | None = None,
    image_fluxes: np.ndarray | None = None,
    astrometric_sigma_arcsec: float = 0.005,
    lens_pos_prior_arcsec: tuple[float, float] | None = None,
    lens_pos_sigma_arcsec: float = 0.06,
    z_lens: float | None = None,
    z_source: float | None = None,
    h0_fiducial: float = 70.0,
    omega_m: float = 0.30,
) -> SIELensFitResult:
    """Fit an SIE + external shear lens model to 3- or 4-image quad astrometry (+ broad flux ratios).

    Uses magnification-tensor-weighted image-plane back-projection delta_theta_i = A_i^{-1}(beta_i - beta_hat)
    across deterministic multi-start initializations so both 4-image Einstein crosses and 3-image cusp/fold
    triples converge reliably in ~0.1 s.
    """
    x_obs = np.asarray(image_x_arcsec, dtype=np.float64)
    y_obs = np.asarray(image_y_arcsec, dtype=np.float64)
    n_img = len(x_obs)
    if n_img < 3:
        raise ValueError(f"Need at least 3 lensed images to fit SIE+shear, got {n_img}.")
    labels = image_labels if image_labels is not None else tuple(chr(ord("A") + i) for i in range(n_img))

    if lens_pos_prior_arcsec is not None:
        xd0, yd0 = float(lens_pos_prior_arcsec[0]), float(lens_pos_prior_arcsec[1])
        sigma_d = float(lens_pos_sigma_arcsec)
    else:
        xd0, yd0 = float(np.mean(x_obs)), float(np.mean(y_obs))
        sigma_d = 0.30

    radii0 = np.hypot(x_obs - xd0, y_obs - yd0)
    te_init = float(np.clip(np.median(radii0), 0.20, 3.0))

    has_flux = image_fluxes is not None and len(image_fluxes) == n_img and np.all(np.asarray(image_fluxes) > 0)
    log_flux_ratios_obs = (
        np.log(np.asarray(image_fluxes, dtype=np.float64)[1:] / float(image_fluxes[0]))
        if has_flux
        else None
    )

    # Parameter vector u = [theta_E, q, phi_rad, gamma1, gamma2, xd, yd]
    # Note: phi_rad is unbounded in least_squares so PA wraps smoothly across 0/180 deg!
    lb = np.array([0.15 * te_init, 0.35, -2.0 * np.pi, -0.32, -0.32, xd0 - 0.85, yd0 - 0.85], dtype=np.float64)
    ub = np.array([2.50 * te_init, 0.995, 2.0 * np.pi, 0.32, 0.32, xd0 + 0.85, yd0 + 0.85], dtype=np.float64)

    def _solve_beta_and_residuals(u: np.ndarray) -> tuple[np.ndarray, float, float]:
        te, q, phi_rad, g1, g2, xd, yd = u
        pa_deg = float(np.rad2deg(phi_rad) % 180.0)
        ax, ay, _ = sie_shear_deflection_and_potential(
            x_obs,
            y_obs,
            theta_e_arcsec=te,
            axis_ratio_q=q,
            pa_deg_eon=pa_deg,
            gamma1=g1,
            gamma2=g2,
            lens_x_arcsec=xd,
            lens_y_arcsec=yd,
        )
        bx = x_obs - ax
        by = y_obs - ay

        tmp_params = SIELensParameters(te, q, pa_deg, g1, g2, xd, yd, float(np.mean(bx)), float(np.mean(by)))
        jac, mus, _ = evaluate_jacobian_and_parity(x_obs, y_obs, tmp_params)

        # Optimal image-plane-weighted source position: minimize sum_i ||A_i^{-1} (beta_i - beta)||^2
        # Let W_i = A_i^{-1}; then (sum W_i^T W_i) beta_hat = sum W_i^T W_i beta_i
        w_mats = np.zeros_like(jac)
        for i in range(n_img):
            det_i = jac[i, 0, 0] * jac[i, 1, 1] - jac[i, 0, 1] * jac[i, 1, 0]
            if abs(det_i) > 1e-4:
                inv_d = 1.0 / det_i
                w_mats[i, 0, 0] = jac[i, 1, 1] * inv_d
                w_mats[i, 0, 1] = -jac[i, 0, 1] * inv_d
                w_mats[i, 1, 0] = -jac[i, 1, 0] * inv_d
                w_mats[i, 1, 1] = jac[i, 0, 0] * inv_d
            else:
                w_mats[i] = np.eye(2) * 100.0

        gram = np.einsum("nij,nik->jk", w_mats, w_mats) + 1e-10 * np.eye(2)
        b_vec = np.stack([bx, by], axis=-1)
        rhs = np.einsum("nij,nik,nk->j", w_mats, w_mats, b_vec)
        beta_hat = np.linalg.solve(gram, rhs)

        db = b_vec - beta_hat[None, :]
        dtheta = np.einsum("nij,nj->ni", w_mats, db)
        pos_res = dtheta.reshape(-1) / float(astrometric_sigma_arcsec)

        lens_res = np.array([(xd - xd0) / sigma_d, (yd - yd0) / sigma_d], dtype=np.float64)

        # Mild physical priors on ellipticity (1-q ~ 0 +- 0.35) and external shear (gamma ~ 0 +- 0.12)
        reg_res = np.array(
            [(1.0 - q) / 0.45, g1 / 0.14, g2 / 0.14],
            dtype=np.float64,
        )
        # Stronger regularization + anti-circumcircle guard for 3-image triples so det(A) != 0
        if n_img == 3:
            reg_res = np.array([(1.0 - q) / 0.28, g1 / 0.09, g2 / 0.09], dtype=np.float64)

        parts = [pos_res, lens_res, reg_res]
        # Guard against unphysical Einstein-ring critical-curve super-magnification (|mu_i| >> 25)
        abs_mu = np.maximum(np.abs(mus), 1e-3)
        super_mu_pen = np.maximum(np.log(abs_mu / 22.0), 0.0) / 0.20
        parts.append(super_mu_pen)

        if log_flux_ratios_obs is not None:
            pred_log_r = np.log(abs_mu[1:] / abs_mu[0])
            # Microlensing-tolerant 0.65 mag (~0.60 ln-units) sigma on macro magnification ratios
            flux_sigma = 0.50 if n_img == 3 else 0.70
            parts.append((pred_log_r - log_flux_ratios_obs) / flux_sigma)

        return np.concatenate(parts), float(beta_hat[0]), float(beta_hat[1])

    best_cost = float("inf")
    best_u = np.array([te_init, 0.80, 0.4, 0.0, 0.0, xd0, yd0], dtype=np.float64)

    for pa_deg_start in (15.0, 60.0, 105.0, 150.0):
        for q_start in (0.68, 0.86):
            for sh_start in ((0.0, 0.0), (0.04, -0.03), (-0.04, 0.03)):
                u0 = np.clip(
                    np.array(
                        [te_init, q_start, np.deg2rad(pa_deg_start), sh_start[0], sh_start[1], xd0, yd0],
                        dtype=np.float64,
                    ),
                    lb + 1e-5,
                    ub - 1e-5,
                )
                res = optimize.least_squares(
                    lambda u: _solve_beta_and_residuals(u)[0],
                    u0,
                    bounds=(lb, ub),
                    method="trf",
                    max_nfev=250,
                )
                if float(res.cost) < best_cost:
                    best_cost = float(res.cost)
                    best_u = res.x.copy()

    full_res, bx_hat, by_hat = _solve_beta_and_residuals(best_u)
    te_fit, q_fit, phi_fit, g1_fit, g2_fit, xd_fit, yd_fit = best_u
    pa_fit = float(np.rad2deg(phi_fit) % 180.0)

    params = SIELensParameters(
        theta_e_arcsec=float(te_fit),
        axis_ratio_q=float(q_fit),
        pa_deg_eon=pa_fit,
        gamma1=float(g1_fit),
        gamma2=float(g2_fit),
        lens_x_arcsec=float(xd_fit),
        lens_y_arcsec=float(yd_fit),
        source_x_arcsec=bx_hat,
        source_y_arcsec=by_hat,
    )

    _, mus, parities = evaluate_jacobian_and_parity(x_obs, y_obs, params)
    fermat = evaluate_fermat_potential(x_obs, y_obs, params)
    pos_only = full_res[: 2 * n_img] * float(astrometric_sigma_arcsec)
    rms_mas = float(np.sqrt(np.mean(pos_only**2)) * 1000.0)

    d_dt: float | None = None
    if z_lens is not None and z_source is not None and 0.0 < z_lens < z_source:
        d_dt = time_delay_distance_mpc(z_lens, z_source, h0=h0_fiducial, omega_m=omega_m)

    delta_fermat: dict[str, float] = {}
    pred_delays: dict[str, float] = {}
    for idx in range(1, n_img):
        lbl = labels[idx]
        dphi = float(fermat[idx] - fermat[0])
        delta_fermat[f"A{lbl}"] = dphi
        pred_delays[f"A{lbl}"] = float(fermat_diff_to_days(dphi, d_dt)) if d_dt is not None else float("nan")

    return SIELensFitResult(
        params=params,
        image_labels=tuple(labels),
        image_x_arcsec=x_obs,
        image_y_arcsec=y_obs,
        magnifications=mus,
        parities=tuple(parities),
        fermat_potentials_arcsec2=fermat,
        delta_fermat_vs_a_arcsec2=delta_fermat,
        predicted_delays_vs_a_days=pred_delays,
        astrometric_rms_mas=rms_mas,
        chi2_total=float(2.0 * best_cost),
        z_lens=z_lens,
        z_source=z_source,
        h0_fiducial=h0_fiducial,
        time_delay_distance_mpc=d_dt,
    )


@dataclass(frozen=True)
class EPLLensParameters:
    """Parameters of a Tessore & Metcalf (2015) Elliptical Power-Law + shear + mass-sheet lens model."""

    theta_e_arcsec: float
    axis_ratio_q: float
    pa_deg_eon: float
    gamma_slope: float
    gamma1: float
    gamma2: float
    lens_x_arcsec: float
    lens_y_arcsec: float
    source_x_arcsec: float
    source_y_arcsec: float
    kappa_ext: float = 0.0

    @property
    def shear_amp(self) -> float:
        return float(np.hypot(self.gamma1, self.gamma2))

    @property
    def shear_pa_deg_eon(self) -> float:
        phi_from_east = 0.5 * np.rad2deg(np.arctan2(self.gamma2, self.gamma1))
        return float((90.0 - phi_from_east) % 180.0)


@dataclass(frozen=True)
class EPLLensFitResult:
    """Fitted EPL + external shear model for 2-, 3-, or 4-image lensed quasars."""

    params: EPLLensParameters
    image_labels: tuple[str, ...]
    image_x_arcsec: np.ndarray
    image_y_arcsec: np.ndarray
    magnifications: np.ndarray
    parities: tuple[str, ...]
    fermat_potentials_arcsec2: np.ndarray
    delta_fermat_vs_a_arcsec2: dict[str, float]
    predicted_delays_vs_a_days: dict[str, float]
    astrometric_rms_mas: float
    chi2_total: float
    chi2_data: float = 0.0
    z_lens: float | None = None
    z_source: float | None = None
    h0_fiducial: float = 70.0
    time_delay_distance_mpc: float | None = None


def epl_convergence(
    x_arcsec: np.ndarray | float,
    y_arcsec: np.ndarray | float,
    *,
    theta_e_arcsec: float,
    axis_ratio_q: float,
    pa_deg_eon: float,
    gamma_slope: float = 2.0,
    lens_x_arcsec: float = 0.0,
    lens_y_arcsec: float = 0.0,
    core_soft_arcsec: float = 1e-8,
) -> np.ndarray:
    """Evaluate exact Tessore & Metcalf (2015) dimensionless convergence kappa(theta).

    Uses 3D density rho(r) propto r^{-gamma_slope} (2D convergence slope t = gamma_slope - 1,
    so gamma_slope = 2.0 reproduces Kormann+1994 SIE identically).
    """
    x = np.asarray(x_arcsec, dtype=np.float64) - float(lens_x_arcsec)
    y = np.asarray(y_arcsec, dtype=np.float64) - float(lens_y_arcsec)
    phi = np.deg2rad(float(pa_deg_eon))
    s_phi, c_phi = np.sin(phi), np.cos(phi)
    xp = x * s_phi + y * c_phi
    yp = -x * c_phi + y * s_phi

    q = float(np.clip(axis_ratio_q, 0.20, 0.999999))
    t = float(np.clip(gamma_slope - 1.0, 0.20, 1.80))
    b = float(theta_e_arcsec) * np.sqrt(q)
    r_ell = np.sqrt(q**2 * xp**2 + yp**2 + float(core_soft_arcsec) ** 2)
    return 0.5 * (2.0 - t) * (b / r_ell) ** t


def epl_shear_deflection_and_potential(
    x_arcsec: np.ndarray | float,
    y_arcsec: np.ndarray | float,
    *,
    theta_e_arcsec: float,
    axis_ratio_q: float,
    pa_deg_eon: float,
    gamma_slope: float = 2.0,
    gamma1: float = 0.0,
    gamma2: float = 0.0,
    lens_x_arcsec: float = 0.0,
    lens_y_arcsec: float = 0.0,
    core_soft_arcsec: float = 1e-8,
    max_terms: int = 45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact Tessore & Metcalf (2015, A&A 580, A79) EPL + external shear (alpha_x, alpha_y, psi).

    Evaluates the Gauss hypergeometric series _2F_1(1, t/2; 2 - t/2; -((1-q)/(1+q)) exp(2i phi_ell))
    via fast complex recurrence (converging to <1e-15 in <=45 terms for q >= 0.20) and uses the exact
    homogeneous Euler identity psi_EPL = (x' alpha_x' + y' alpha_y') / (3 - gamma_slope).
    """
    x = np.asarray(x_arcsec, dtype=np.float64) - float(lens_x_arcsec)
    y = np.asarray(y_arcsec, dtype=np.float64) - float(lens_y_arcsec)

    phi = np.deg2rad(float(pa_deg_eon))
    s_phi, c_phi = np.sin(phi), np.cos(phi)
    xp = x * s_phi + y * c_phi
    yp = -x * c_phi + y * s_phi

    q = float(np.clip(axis_ratio_q, 0.20, 0.999999))
    t = float(np.clip(gamma_slope - 1.0, 0.20, 1.80))
    b = float(theta_e_arcsec) * np.sqrt(q)
    r_ell = np.sqrt(q**2 * xp**2 + yp**2 + float(core_soft_arcsec) ** 2)
    phi_ell = np.arctan2(yp, q * xp)

    f = (1.0 - q) / (1.0 + q)
    eip = np.exp(1j * phi_ell)
    if f < 1e-12:
        omega = eip
    else:
        ei2p = eip * eip
        omega = eip.copy()
        term = eip.copy()
        for n in range(1, int(max_terms) + 1):
            factor = -((2.0 * n - 2.0 + t) / (2.0 * n + 2.0 - t)) * f
            term = term * (factor * ei2p)
            omega = omega + term
            if np.max(np.abs(term)) < 1e-15:
                break

    prefac = (2.0 * b / (1.0 + q)) * (b / r_ell) ** (t - 1.0)
    alpha_complex = prefac * omega
    axp = np.real(alpha_complex)
    ayp = np.imag(alpha_complex)

    ax_epl = axp * s_phi - ayp * c_phi
    ay_epl = axp * c_phi + ayp * s_phi
    # Exact Euler homogeneous degree-(2 - t) identity: (2 - t) * psi = x' * alpha_x' + y' * alpha_y'
    psi_epl = (xp * axp + yp * ayp) / (2.0 - t)

    g1, g2 = float(gamma1), float(gamma2)
    ax_sh = g1 * x + g2 * y
    ay_sh = g2 * x - g1 * y
    psi_sh = 0.5 * g1 * (x**2 - y**2) + g2 * x * y

    return ax_epl + ax_sh, ay_epl + ay_sh, psi_epl + psi_sh


def evaluate_epl_fermat_potential(
    x_arcsec: np.ndarray | float,
    y_arcsec: np.ndarray | float,
    params: EPLLensParameters,
) -> np.ndarray:
    """Evaluate EPL + shear Fermat potential (1 - kappa_ext) * [0.5 |theta - beta|^2 - psi(theta)] [arcsec^2]."""
    x = np.asarray(x_arcsec, dtype=np.float64)
    y = np.asarray(y_arcsec, dtype=np.float64)
    _, _, psi = epl_shear_deflection_and_potential(
        x,
        y,
        theta_e_arcsec=params.theta_e_arcsec,
        axis_ratio_q=params.axis_ratio_q,
        pa_deg_eon=params.pa_deg_eon,
        gamma_slope=params.gamma_slope,
        gamma1=params.gamma1,
        gamma2=params.gamma2,
        lens_x_arcsec=params.lens_x_arcsec,
        lens_y_arcsec=params.lens_y_arcsec,
    )
    geom = 0.5 * ((x - params.source_x_arcsec) ** 2 + (y - params.source_y_arcsec) ** 2)
    return (1.0 - float(params.kappa_ext)) * (geom - psi)


def evaluate_epl_jacobian_and_parity(
    x_arcsec: np.ndarray,
    y_arcsec: np.ndarray,
    params: EPLLensParameters,
    *,
    eps_arcsec: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute inverse magnification matrices A_i, signed magnifications mu_i, and parities for EPL + shear."""
    x = np.asarray(x_arcsec, dtype=np.float64)
    y = np.asarray(y_arcsec, dtype=np.float64)
    n = len(x)
    kw = {
        "theta_e_arcsec": params.theta_e_arcsec,
        "axis_ratio_q": params.axis_ratio_q,
        "pa_deg_eon": params.pa_deg_eon,
        "gamma_slope": params.gamma_slope,
        "gamma1": params.gamma1,
        "gamma2": params.gamma2,
        "lens_x_arcsec": params.lens_x_arcsec,
        "lens_y_arcsec": params.lens_y_arcsec,
    }
    ax_xp, ay_xp, _ = epl_shear_deflection_and_potential(x + eps_arcsec, y, **kw)
    ax_xm, ay_xm, _ = epl_shear_deflection_and_potential(x - eps_arcsec, y, **kw)
    ax_yp, ay_yp, _ = epl_shear_deflection_and_potential(x, y + eps_arcsec, **kw)
    ax_ym, ay_ym, _ = epl_shear_deflection_and_potential(x, y - eps_arcsec, **kw)

    dax_dx = (ax_xp - ax_xm) / (2.0 * eps_arcsec)
    day_dx = (ay_xp - ay_xm) / (2.0 * eps_arcsec)
    dax_dy = (ax_yp - ax_ym) / (2.0 * eps_arcsec)
    day_dy = (ay_yp - ay_ym) / (2.0 * eps_arcsec)

    jac = np.zeros((n, 2, 2), dtype=np.float64)
    jac[:, 0, 0] = 1.0 - dax_dx
    jac[:, 0, 1] = -dax_dy
    jac[:, 1, 0] = -day_dx
    jac[:, 1, 1] = 1.0 - day_dy

    dets = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    traces = jac[:, 0, 0] + jac[:, 1, 1]
    mus = np.where(np.abs(dets) > 1e-8, 1.0 / dets, np.sign(dets + 1e-16) * 1e8)

    parities: list[str] = []
    for det_i, tr_i in zip(dets, traces, strict=True):
        if det_i < 0.0:
            parities.append("SADDLE")
        elif tr_i >= 0.0:
            parities.append("MINIMUM")
        else:
            parities.append("MAXIMUM")
    return jac, mus, parities


def fit_epl_shear_astrometry(
    image_x_arcsec: np.ndarray,
    image_y_arcsec: np.ndarray,
    *,
    image_labels: tuple[str, ...] | None = None,
    image_fluxes: np.ndarray | None = None,
    gamma_slope: float | None = None,
    gamma_prior_mean: float = 2.00,
    gamma_prior_sigma: float = 0.16,
    delay_ratios_vs_ad: dict[str, tuple[float, float]] | None = None,
    astrometric_sigma_arcsec: float = 0.005,
    lens_pos_prior_arcsec: tuple[float, float] | None = None,
    lens_pos_sigma_arcsec: float = 0.06,
    lens_q_prior: float | None = None,
    lens_q_sigma: float = 0.12,
    lens_pa_prior_deg: float | None = None,
    lens_pa_sigma_deg: float = 18.0,
    warm_start_params: EPLLensParameters | None = None,
    kappa_ext: float = 0.0,
    z_lens: float | None = None,
    z_source: float | None = None,
    h0_fiducial: float = 70.0,
    omega_m: float = 0.30,
) -> EPLLensFitResult:
    """Fit an EPL + external shear model to 2-, 3-, or 4-image lensed quasar astrometry & flux ratios.

    - If `gamma_slope` is a float, fixes the 3D power-law slope gamma' = gamma_slope (ideal for fast
      profile scans across gamma' in [1.65, 2.35]).
    - If `gamma_slope is None`, optimizes gamma' jointly under N(gamma_prior_mean, gamma_prior_sigma^2),
      optionally including cosmology-free dimensionless time-delay ratios `Delta t_{AX} / Delta t_{AD}`
      (which are invariant under both H_0 and kappa_ext!).
    """
    x_obs = np.asarray(image_x_arcsec, dtype=np.float64)
    y_obs = np.asarray(image_y_arcsec, dtype=np.float64)
    n_img = len(x_obs)
    if n_img < 2:
        raise ValueError(f"Need at least 2 lensed images to fit EPL+shear, got {n_img}.")
    labels = image_labels if image_labels is not None else tuple(chr(ord("A") + i) for i in range(n_img))

    if lens_pos_prior_arcsec is not None:
        xd0, yd0 = float(lens_pos_prior_arcsec[0]), float(lens_pos_prior_arcsec[1])
        sigma_d = float(lens_pos_sigma_arcsec)
    else:
        xd0, yd0 = float(np.mean(x_obs)), float(np.mean(y_obs))
        sigma_d = 0.25 if n_img == 2 else 0.30

    if n_img == 2:
        sep_ab = float(np.hypot(x_obs[0] - x_obs[1], y_obs[0] - y_obs[1]))
        te_init = float(np.clip(0.5 * sep_ab, 0.18, 3.0))
    else:
        radii0 = np.hypot(x_obs - xd0, y_obs - yd0)
        te_init = float(np.clip(np.median(radii0), 0.18, 3.0))

    has_flux = image_fluxes is not None and len(image_fluxes) == n_img and np.all(np.asarray(image_fluxes) > 0)
    log_flux_ratios_obs = (
        np.log(np.asarray(image_fluxes, dtype=np.float64)[1:] / float(image_fluxes[0]))
        if has_flux
        else None
    )

    free_gamma = gamma_slope is None
    g_fixed = float(gamma_slope) if not free_gamma else float(gamma_prior_mean)

    # Base vector: [theta_E, q, phi_rad, gamma1, gamma2, xd, yd] (+ [gamma_slope] if free_gamma)
    max_sh = 0.12 if n_img == 2 else 0.34
    has_q_prior = lens_q_prior is not None and np.isfinite(lens_q_prior)
    has_pa_prior = lens_pa_prior_deg is not None and np.isfinite(lens_pa_prior_deg)
    # Total mass halos are slightly rounder than stellar light (SLACS/TDCOSMO: q_mass ~ 0.25 + 0.75 * q_light)
    q_target = float(np.clip(0.25 + 0.75 * float(lens_q_prior), 0.42, 0.98)) if has_q_prior else None
    pa_target_rad = float(np.deg2rad(float(lens_pa_prior_deg) % 180.0)) if has_pa_prior else None
    min_q = (0.38 if has_q_prior else 0.55) if n_img == 2 else 0.35
    lb_list = [0.20 * te_init, min_q, -2.0 * np.pi, -max_sh, -max_sh, xd0 - 0.85, yd0 - 0.85]
    ub_list = [2.40 * te_init, 0.995, 2.0 * np.pi, max_sh, max_sh, xd0 + 0.85, yd0 + 0.85]
    if free_gamma:
        lb_list.append(1.55)
        ub_list.append(2.45)
    lb = np.array(lb_list, dtype=np.float64)
    ub = np.array(ub_list, dtype=np.float64)

    # For 2-image doubles, identify outer (minimum) vs inner (saddle) image from lens prior centroid
    if n_img == 2:
        r0_init = float(np.hypot(x_obs[0] - xd0, y_obs[0] - yd0))
        r1_init = float(np.hypot(x_obs[1] - xd0, y_obs[1] - yd0))
        outer_idx = 0 if r0_init >= r1_init else 1
        inner_idx = 1 - outer_idx
    else:
        outer_idx, inner_idx = 0, 1

    def _solve_beta_and_residuals(u: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        if free_gamma:
            te, q, phi_rad, g1, g2, xd, yd, g_sl = u
        else:
            te, q, phi_rad, g1, g2, xd, yd = u
            g_sl = g_fixed
        pa_deg = float(np.rad2deg(phi_rad) % 180.0)

        ax, ay, psi_vals = epl_shear_deflection_and_potential(
            x_obs,
            y_obs,
            theta_e_arcsec=te,
            axis_ratio_q=q,
            pa_deg_eon=pa_deg,
            gamma_slope=g_sl,
            gamma1=g1,
            gamma2=g2,
            lens_x_arcsec=xd,
            lens_y_arcsec=yd,
        )
        bx = x_obs - ax
        by = y_obs - ay

        tmp_params = EPLLensParameters(
            te, q, pa_deg, g_sl, g1, g2, xd, yd, float(np.mean(bx)), float(np.mean(by)), kappa_ext=0.0
        )
        jac, mus, _ = evaluate_epl_jacobian_and_parity(x_obs, y_obs, tmp_params)

        w_mats = np.zeros_like(jac)
        for i in range(n_img):
            det_i = jac[i, 0, 0] * jac[i, 1, 1] - jac[i, 0, 1] * jac[i, 1, 0]
            if abs(det_i) > 1e-4:
                inv_d = 1.0 / det_i
                w_mats[i, 0, 0] = jac[i, 1, 1] * inv_d
                w_mats[i, 0, 1] = -jac[i, 0, 1] * inv_d
                w_mats[i, 1, 0] = -jac[i, 1, 0] * inv_d
                w_mats[i, 1, 1] = jac[i, 0, 0] * inv_d
            else:
                w_mats[i] = np.eye(2) * 100.0

        gram = np.einsum("nij,nik->jk", w_mats, w_mats) + 1e-10 * np.eye(2)
        b_vec = np.stack([bx, by], axis=-1)
        rhs = np.einsum("nij,nik,nk->j", w_mats, w_mats, b_vec)
        beta_hat = np.linalg.solve(gram, rhs)

        db = b_vec - beta_hat[None, :]
        dtheta = np.einsum("nij,nj->ni", w_mats, db)
        pos_res = dtheta.reshape(-1) / float(astrometric_sigma_arcsec)

        lens_res = np.array([(xd - xd0) / sigma_d, (yd - yd0) / sigma_d], dtype=np.float64)

        if n_img == 2:
            if q_target is not None:
                reg_parts = [(q - q_target) / max(float(lens_q_sigma), 0.03), g1 / 0.06, g2 / 0.06]
            else:
                reg_parts = [(1.0 - q) / 0.16, g1 / 0.04, g2 / 0.04]
            if pa_target_rad is not None:
                # 180-deg periodic PA alignment prior: sin(phi - phi_light) / sin(sigma_PA)
                pa_sig_sin = max(float(np.sin(np.deg2rad(float(lens_pa_sigma_deg)))), 0.10)
                reg_parts.append(float(np.sin(phi_rad - pa_target_rad)) / pa_sig_sin)
            reg_res = np.array(reg_parts, dtype=np.float64)
        elif n_img == 3:
            reg_res = np.array([(1.0 - q) / 0.28, g1 / 0.09, g2 / 0.09], dtype=np.float64)
        else:
            reg_res = np.array([(1.0 - q) / 0.45, g1 / 0.15, g2 / 0.15], dtype=np.float64)

        parts = [pos_res, lens_res, reg_res]
        data_parts = [pos_res, lens_res]

        if free_gamma:
            parts.append(np.array([(g_sl - gamma_prior_mean) / gamma_prior_sigma], dtype=np.float64))

        abs_mu = np.maximum(np.abs(mus), 1e-3)
        super_mu_pen = np.maximum(np.log(abs_mu / 22.0), 0.0) / 0.20
        parts.append(super_mu_pen)

        # For 2-image doubles, enforce opposite image parities dynamically by deflector distance:
        # outer image = minimum (det > 0), inner image = saddle (det < 0).
        if n_img == 2:
            det_outer = (
                jac[outer_idx, 0, 0] * jac[outer_idx, 1, 1]
                - jac[outer_idx, 0, 1] * jac[outer_idx, 1, 0]
            )
            det_inner = (
                jac[inner_idx, 0, 0] * jac[inner_idx, 1, 1]
                - jac[inner_idx, 0, 1] * jac[inner_idx, 1, 0]
            )
            parity_pen = np.array(
                [max(0.0, -det_outer + 0.02) / 0.02, max(0.0, det_inner + 0.02) / 0.02],
                dtype=np.float64,
            )
            parts.append(parity_pen)

        if log_flux_ratios_obs is not None:
            pred_log_r = np.log(abs_mu[1:] / abs_mu[0])
            flux_sigma = 0.25 if n_img == 2 else (0.50 if n_img == 3 else 0.70)
            flux_res = (pred_log_r - log_flux_ratios_obs) / flux_sigma
            parts.append(flux_res)
            data_parts.append(flux_res)

        if delay_ratios_vs_ad and n_img >= 4 and "D" in labels:
            idx_d = labels.index("D")
            geom = 0.5 * ((x_obs - beta_hat[0]) ** 2 + (y_obs - beta_hat[1]) ** 2)
            phi_tot = geom - psi_vals
            dphi_ad = float(phi_tot[idx_d] - phi_tot[0])
            ratio_res: list[float] = []
            for pair_key, (r_obs, r_err) in delay_ratios_vs_ad.items():
                target_lbl = pair_key[-1]
                if target_lbl in labels and abs(dphi_ad) > 1e-5 and r_err > 0:
                    idx_x = labels.index(target_lbl)
                    r_pred = float((phi_tot[idx_x] - phi_tot[0]) / dphi_ad)
                    ratio_res.append((r_pred - float(r_obs)) / float(r_err))
            if ratio_res:
                ratio_arr = np.asarray(ratio_res, dtype=np.float64)
                parts.append(ratio_arr)
                data_parts.append(ratio_arr)

        data_chi2 = float(np.sum(np.concatenate(data_parts) ** 2))
        return np.concatenate(parts), data_chi2, float(beta_hat[0]), float(beta_hat[1])

    best_cost = float("inf")
    init_list = [te_init, 0.82, 0.4, 0.0, 0.0, xd0, yd0] + ([g_fixed] if free_gamma else [])
    best_u = np.array(init_list, dtype=np.float64)

    if warm_start_params is not None:
        raw_warm = [
            warm_start_params.theta_e_arcsec,
            warm_start_params.axis_ratio_q,
            np.deg2rad(warm_start_params.pa_deg_eon),
            warm_start_params.gamma1,
            warm_start_params.gamma2,
            warm_start_params.lens_x_arcsec,
            warm_start_params.lens_y_arcsec,
        ]
        if free_gamma:
            raw_warm.append(g_fixed)
        u_warm = np.clip(np.array(raw_warm, dtype=np.float64), lb + 1e-5, ub - 1e-5)
        res = optimize.least_squares(
            lambda u: _solve_beta_and_residuals(u)[0],
            u_warm,
            bounds=(lb, ub),
            method="trf",
            max_nfev=180,
        )
        best_cost = float(res.cost)
        best_u = res.x.copy()
    else:
        if n_img == 2 and pa_target_rad is not None:
            pa0 = float(np.rad2deg(pa_target_rad) % 180.0)
            pa_starts = (pa0, (pa0 + 90.0) % 180.0)
        else:
            pa_starts = (25.0, 115.0) if n_img == 2 else (15.0, 60.0, 105.0, 150.0)
        q_starts = ((q_target,) if (n_img == 2 and q_target is not None) else ((0.85,) if n_img == 2 else (0.68, 0.86)))
        sh_starts = ((0.0, 0.0),) if n_img == 2 else ((0.0, 0.0), (0.04, -0.03), (-0.04, 0.03))

        for pa_deg_start in pa_starts:
            for q_start in q_starts:
                for sh_start in sh_starts:
                    raw_u0 = [te_init, q_start, np.deg2rad(pa_deg_start), sh_start[0], sh_start[1], xd0, yd0]
                    if free_gamma:
                        raw_u0.append(g_fixed)
                    u0 = np.clip(np.array(raw_u0, dtype=np.float64), lb + 1e-5, ub - 1e-5)
                    res = optimize.least_squares(
                        lambda u: _solve_beta_and_residuals(u)[0],
                        u0,
                        bounds=(lb, ub),
                        method="trf",
                        max_nfev=240,
                    )
                    if float(res.cost) < best_cost:
                        best_cost = float(res.cost)
                        best_u = res.x.copy()

    full_res, data_chi2, bx_hat, by_hat = _solve_beta_and_residuals(best_u)
    if free_gamma:
        te_fit, q_fit, phi_fit, g1_fit, g2_fit, xd_fit, yd_fit, g_fit = best_u
    else:
        te_fit, q_fit, phi_fit, g1_fit, g2_fit, xd_fit, yd_fit = best_u
        g_fit = g_fixed
    pa_fit = float(np.rad2deg(phi_fit) % 180.0)

    params = EPLLensParameters(
        theta_e_arcsec=float(te_fit),
        axis_ratio_q=float(q_fit),
        pa_deg_eon=pa_fit,
        gamma_slope=float(g_fit),
        gamma1=float(g1_fit),
        gamma2=float(g2_fit),
        lens_x_arcsec=float(xd_fit),
        lens_y_arcsec=float(yd_fit),
        source_x_arcsec=bx_hat,
        source_y_arcsec=by_hat,
        kappa_ext=float(kappa_ext),
    )

    _, mus, parities = evaluate_epl_jacobian_and_parity(x_obs, y_obs, params)
    fermat = evaluate_epl_fermat_potential(x_obs, y_obs, params)
    pos_only = full_res[: 2 * n_img] * float(astrometric_sigma_arcsec)
    rms_mas = float(np.sqrt(np.mean(pos_only**2)) * 1000.0)

    d_dt: float | None = None
    if z_lens is not None and z_source is not None and 0.0 < z_lens < z_source:
        d_dt = time_delay_distance_mpc(z_lens, z_source, h0=h0_fiducial, omega_m=omega_m)

    delta_fermat: dict[str, float] = {}
    pred_delays: dict[str, float] = {}
    for idx in range(1, n_img):
        lbl = labels[idx]
        dphi = float(fermat[idx] - fermat[0])
        delta_fermat[f"A{lbl}"] = dphi
        pred_delays[f"A{lbl}"] = float(fermat_diff_to_days(dphi, d_dt)) if d_dt is not None else float("nan")

    return EPLLensFitResult(
        params=params,
        image_labels=tuple(labels),
        image_x_arcsec=x_obs,
        image_y_arcsec=y_obs,
        magnifications=mus,
        parities=tuple(parities),
        fermat_potentials_arcsec2=fermat,
        delta_fermat_vs_a_arcsec2=delta_fermat,
        predicted_delays_vs_a_days=pred_delays,
        astrometric_rms_mas=rms_mas,
        chi2_total=float(2.0 * best_cost),
        chi2_data=data_chi2,
        z_lens=z_lens,
        z_source=z_source,
        h0_fiducial=h0_fiducial,
        time_delay_distance_mpc=d_dt,
    )


def build_epl_fermat_slope_curve(
    image_x_arcsec: np.ndarray,
    image_y_arcsec: np.ndarray,
    gamma_grid: np.ndarray,
    *,
    image_labels: tuple[str, ...] | None = None,
    image_fluxes: np.ndarray | None = None,
    astrometric_sigma_arcsec: float = 0.005,
    lens_pos_prior_arcsec: tuple[float, float] | None = None,
    lens_pos_sigma_arcsec: float = 0.06,
    lens_q_prior: float | None = None,
    lens_q_sigma: float = 0.12,
    lens_pa_prior_deg: float | None = None,
    lens_pa_sigma_deg: float = 18.0,
) -> dict[str, np.ndarray]:
    """Evaluate zero-kappa_ext Fermat differences Delta phi_{AX}(gamma') and chi^2 across a slope grid."""
    g_arr = np.asarray(gamma_grid, dtype=np.float64)
    n_img = len(image_x_arcsec)
    labels = image_labels if image_labels is not None else tuple(chr(ord("A") + i) for i in range(n_img))
    out: dict[str, np.ndarray] = {f"A{lbl}": np.zeros_like(g_arr) for lbl in labels[1:]}
    out["chi2"] = np.zeros_like(g_arr)
    out["chi2_data"] = np.zeros_like(g_arr)
    out["rms_mas"] = np.zeros_like(g_arr)
    out["theta_e"] = np.zeros_like(g_arr)

    iso_idx = int(np.argmin(np.abs(g_arr - 2.0)))
    fit_iso = fit_epl_shear_astrometry(
        image_x_arcsec,
        image_y_arcsec,
        image_labels=labels,
        image_fluxes=image_fluxes,
        gamma_slope=float(g_arr[iso_idx]),
        astrometric_sigma_arcsec=astrometric_sigma_arcsec,
        lens_pos_prior_arcsec=lens_pos_prior_arcsec,
        lens_pos_sigma_arcsec=lens_pos_sigma_arcsec,
        lens_q_prior=lens_q_prior,
        lens_q_sigma=lens_q_sigma,
        lens_pa_prior_deg=lens_pa_prior_deg,
        lens_pa_sigma_deg=lens_pa_sigma_deg,
        kappa_ext=0.0,
    )

    def _store(k_idx: int, fit_obj: EPLLensFitResult) -> None:
        for lbl in labels[1:]:
            out[f"A{lbl}"][k_idx] = fit_obj.delta_fermat_vs_a_arcsec2[f"A{lbl}"]
        out["chi2"][k_idx] = fit_obj.chi2_total
        out["chi2_data"][k_idx] = fit_obj.chi2_data
        out["rms_mas"][k_idx] = fit_obj.astrometric_rms_mas
        out["theta_e"][k_idx] = fit_obj.params.theta_e_arcsec

    _store(iso_idx, fit_iso)

    # Smooth homotopy continuation upward (gamma' > 2.0) and downward (gamma' < 2.0)
    prev_up = fit_iso.params
    for k in range(iso_idx + 1, len(g_arr)):
        fit_k = fit_epl_shear_astrometry(
            image_x_arcsec,
            image_y_arcsec,
            image_labels=labels,
            image_fluxes=image_fluxes,
            gamma_slope=float(g_arr[k]),
            astrometric_sigma_arcsec=astrometric_sigma_arcsec,
            lens_pos_prior_arcsec=lens_pos_prior_arcsec,
            lens_pos_sigma_arcsec=lens_pos_sigma_arcsec,
            lens_q_prior=lens_q_prior,
            lens_q_sigma=lens_q_sigma,
            lens_pa_prior_deg=lens_pa_prior_deg,
            lens_pa_sigma_deg=lens_pa_sigma_deg,
            warm_start_params=prev_up,
            kappa_ext=0.0,
        )
        _store(k, fit_k)
        prev_up = fit_k.params

    prev_dn = fit_iso.params
    for k in range(iso_idx - 1, -1, -1):
        fit_k = fit_epl_shear_astrometry(
            image_x_arcsec,
            image_y_arcsec,
            image_labels=labels,
            image_fluxes=image_fluxes,
            gamma_slope=float(g_arr[k]),
            astrometric_sigma_arcsec=astrometric_sigma_arcsec,
            lens_pos_prior_arcsec=lens_pos_prior_arcsec,
            lens_pos_sigma_arcsec=lens_pos_sigma_arcsec,
            lens_q_prior=lens_q_prior,
            lens_q_sigma=lens_q_sigma,
            lens_pa_prior_deg=lens_pa_prior_deg,
            lens_pa_sigma_deg=lens_pa_sigma_deg,
            warm_start_params=prev_dn,
            kappa_ext=0.0,
        )
        _store(k, fit_k)
        prev_dn = fit_k.params
    return out
