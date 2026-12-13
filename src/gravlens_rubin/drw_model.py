"""Local JAX + tinygp multi-band Damped Random Walk (DRW) time-delay inference engine.

Supports two physical regimes for Gaia DR4 GravLens + Rubin ugrizy light curves:
1. Resolved two-component mode (theta >= ~1.2"): joint multi-band cross-component DRW GP
   with shared cosmological delay delta_t and linear microlensing drift nuisance terms.
2. Unresolved/blended echo mode (theta < ~1.2"): exact delayed-mixture DRW GP informed by
   Gaia DR4's space-measured flux ratio f_B / f_A (extending QUELLS arXiv:2611.38153v1).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path("data/.jax_cache").resolve()))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.5")

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import optimize
from tinygp import GaussianProcess, kernels

jax.config.update("jax_enable_x64", True)


class DelayedMultiBandDRWKernel(kernels.Kernel):
    """Exact multi-band, two-component time-delayed Damped Random Walk kernel.

    Input X is a tuple (t, comp_idx, band_idx) where:
    - t: float64 array of observation epochs (days)
    - comp_idx: int32 array (0 for primary image A, 1 for secondary image B)
    - band_idx: int32 array in [0, n_bands - 1]
    """

    tau: jax.Array
    band_amps: jax.Array
    flux_ratio: jax.Array
    delay: jax.Array
    coupled: bool

    def __init__(
        self,
        tau: jax.Array,
        band_amps: jax.Array,
        flux_ratio: jax.Array,
        delay: jax.Array,
        *,
        coupled: bool = True,
    ) -> None:
        self.tau = tau
        self.band_amps = band_amps
        self.flux_ratio = flux_ratio
        self.delay = delay
        self.coupled = coupled

    def evaluate(self, X1: tuple[jax.Array, jax.Array, jax.Array], X2: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        t1, c1, b1 = X1
        t2, c2, b2 = X2
        s1 = self.band_amps[b1] * jnp.where(c1 == 1, self.flux_ratio, 1.0)
        s2 = self.band_amps[b2] * jnp.where(c2 == 1, self.flux_ratio, 1.0)

        if self.coupled:
            t1_eff = t1 - jnp.where(c1 == 1, self.delay, 0.0)
            t2_eff = t2 - jnp.where(c2 == 1, self.delay, 0.0)
            return s1 * s2 * jnp.exp(-jnp.abs(t1_eff - t2_eff) / self.tau)

        same_comp = jnp.where(c1 == c2, 1.0, 0.0)
        return same_comp * s1 * s2 * jnp.exp(-jnp.abs(t1 - t2) / self.tau)


class MicrolensedMultiBandDRWKernel(kernels.Kernel):
    """Joint multi-band time-delayed DRW + twice-differentiable Matérn-5/2 microlensing GP kernel.

    Models observed variations across arbitrary survey bands (e.g. Gaia G in e-/s + Rubin ugrizy in nJy) as:
      K_total = K_intrinsic_DRW(t_eff; tau, band_amps, flux_ratio) + I(c1=1, c2=1) * K_micro_Mat52(dt; sigma_micro, tau_micro)
    Matérn-5/2 is twice-differentiable (zero linear |dt| cusp at dt -> 0), making it locally orthogonal in
    roughness to the C^0 Ornstein-Uhlenbeck DRW cusp while capturing smooth stellar microlensing caustics.
    Both coupled (H1) and uncoupled (H0) hypotheses share the exact same marginal Matérn-5/2 microlensing
    covariance on Component B so single-component flexibility matches identically under H1 and H0.
    """

    tau: jax.Array
    band_amps: jax.Array
    flux_ratio: jax.Array
    delay: jax.Array
    sigma_micro: jax.Array
    tau_micro: jax.Array
    coupled: bool

    def __init__(
        self,
        tau: jax.Array,
        band_amps: jax.Array,
        flux_ratio: jax.Array,
        delay: jax.Array,
        sigma_micro: jax.Array,
        tau_micro: jax.Array,
        *,
        coupled: bool = True,
    ) -> None:
        self.tau = tau
        self.band_amps = band_amps
        self.flux_ratio = flux_ratio
        self.delay = delay
        self.sigma_micro = sigma_micro
        self.tau_micro = tau_micro
        self.coupled = coupled

    def evaluate(
        self,
        X1: tuple[jax.Array, jax.Array, jax.Array],
        X2: tuple[jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        t1, c1, b1 = X1
        t2, c2, b2 = X2
        a1 = self.band_amps[b1]
        a2 = self.band_amps[b2]
        s1 = a1 * jnp.where(c1 == 1, self.flux_ratio, 1.0)
        s2 = a2 * jnp.where(c2 == 1, self.flux_ratio, 1.0)

        if self.coupled:
            t1_eff = t1 - jnp.where(c1 == 1, self.delay, 0.0)
            t2_eff = t2 - jnp.where(c2 == 1, self.delay, 0.0)
            k_int = s1 * s2 * jnp.exp(-jnp.abs(t1_eff - t2_eff) / self.tau)
        else:
            same_comp = jnp.where(c1 == c2, 1.0, 0.0)
            k_int = same_comp * s1 * s2 * jnp.exp(-jnp.abs(t1 - t2) / self.tau)

        both_b = jnp.where((c1 == 1) & (c2 == 1), 1.0, 0.0)
        r_mat = jnp.sqrt(5.0) * jnp.abs(t1 - t2) / self.tau_micro
        k_micro = (
            both_b
            * (self.sigma_micro**2)
            * a1
            * a2
            * (1.0 + r_mat + (r_mat**2) / 3.0)
            * jnp.exp(-r_mat)
        )
        return k_int + k_micro


class BlendedEchoDRWKernel(kernels.Kernel):
    """Exact delayed-mixture DRW kernel for spatially blended Rubin light curves.

    Models F_tot,b(t) = a_b * [u(t) + r * u(t - delay)] where u(t) ~ DRW(tau).
    Setting flux_ratio = 0 recovers the single-source unlensed quasar null hypothesis H0.
    """

    tau: jax.Array
    band_amps: jax.Array
    flux_ratio: jax.Array
    delay: jax.Array

    def __init__(
        self,
        tau: jax.Array,
        band_amps: jax.Array,
        flux_ratio: jax.Array,
        delay: jax.Array,
    ) -> None:
        self.tau = tau
        self.band_amps = band_amps
        self.flux_ratio = flux_ratio
        self.delay = delay

    def evaluate(self, X1: tuple[jax.Array, jax.Array], X2: tuple[jax.Array, jax.Array]) -> jax.Array:
        t1, b1 = X1
        t2, b2 = X2
        dt = t1 - t2
        amp = self.band_amps[b1] * self.band_amps[b2]
        r = self.flux_ratio
        k0 = jnp.exp(-jnp.abs(dt) / self.tau)
        kp = jnp.exp(-jnp.abs(dt - self.delay) / self.tau)
        km = jnp.exp(-jnp.abs(dt + self.delay) / self.tau)
        return amp * ((1.0 + r * r) * k0 + r * (kp + km))


@dataclass(frozen=True)
class TimeDelayFitResult:
    mode: str
    delay_days: float
    delay_err_days: float
    tau_days: float
    flux_ratio: float
    band_amplitudes: dict[str, float]
    log_likelihood_lensed: float
    log_likelihood_null: float
    delta_log_likelihood: float
    delta_bic: float
    n_epochs: int
    delay_grid: np.ndarray
    profile_log_likelihood: np.ndarray
    hit_delay_bound: bool = False
    hit_tau_bound: bool = False
    hit_flux_ratio_bound: bool = False
    is_interior_optimum: bool = True
    sigma_micro: float = 0.0
    tau_micro_days: float = float("nan")


def _compute_per_band_scales(
    y_raw: np.ndarray,
    y_err_raw: np.ndarray,
    comp_idx_np: np.ndarray,
    band_idx_np: np.ndarray,
    n_bands: int,
) -> np.ndarray:
    """Compute a single shared scale per band across A & B after removing per-(component, band) means.

    Preserves the exact physical magnification ratio `f_B / f_A` within every band while allowing
    heterogeneous multi-survey flux units (e.g. Gaia G in e-/s and Rubin ugrizy in nJy) to share O(1)
    dimensionless GP hyperparameters.
    """
    scales = np.ones(n_bands, dtype=np.float64)
    for b in range(n_bands):
        b_mask = band_idx_np == b
        if not np.any(b_mask):
            continue
        resids: list[np.ndarray] = []
        for c in (0, 1):
            cb_mask = b_mask & (comp_idx_np == c)
            if np.any(cb_mask):
                vals = y_raw[cb_mask]
                resids.append(vals - float(np.median(vals)))
        r_all = np.concatenate(resids) if resids else y_raw[b_mask]
        disp = float(np.std(r_all)) if len(r_all) >= 2 else 0.0
        err_med = float(np.median(y_err_raw[b_mask]))
        scales[b] = max(disp, err_med, 1e-6)
    return scales


def _build_design_matrix(
    t_norm: np.ndarray,
    comp_idx: np.ndarray,
    band_idx: np.ndarray,
    n_bands: int,
    *,
    include_second_component: bool,
    microlensing_poly_order: int = 1,
) -> np.ndarray:
    """Construct linear nuisance basis: per-(component, band) offsets + optional B microlensing drift."""
    cols: list[np.ndarray] = []
    for b in range(n_bands):
        mask_a = (band_idx == b) & (comp_idx == 0)
        if np.any(mask_a):
            cols.append(mask_a.astype(float))
        if include_second_component:
            mask_b = (band_idx == b) & (comp_idx == 1)
            if np.any(mask_b):
                cols.append(mask_b.astype(float))
                for p in range(1, microlensing_poly_order + 1):
                    cols.append(np.where(mask_b, t_norm**p, 0.0))
    if not cols:
        return np.ones((len(t_norm), 1), dtype=float)
    return np.column_stack(cols)


def _flux_to_mag_space(flux: np.ndarray, flux_err: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert positive linear fluxes into relative magnitudes m = -2.5 log10(F) and propagated errors.

    In magnitude (log-flux) space, multiplicative macro-magnification becomes an additive constant
    absorbed by the GLS mean, multiplicative stellar microlensing becomes an additive smooth GP,
    and the intrinsic quasar DRW process is log-normal in flux.
    """
    f_pos = np.maximum(np.asarray(flux, dtype=np.float64), 1e-12)
    f_err = np.maximum(np.asarray(flux_err, dtype=np.float64), 1e-12)
    mag = -2.5 * np.log10(f_pos)
    mag_err = (2.5 / np.log(10.0)) * (f_err / f_pos)
    return mag, mag_err


def _gls_profiled_log_likelihood(gp: GaussianProcess, y: jax.Array, design: jax.Array) -> jax.Array:
    """Evaluate exact REML GP marginal log-likelihood integrating out flat-prior linear mean parameters.

    Includes the Restricted Maximum Likelihood (REML) Laplace determinant `-0.5 * log|Phi^T K^-1 Phi|`
    (Harville 1974; Luger et al. 2017) so variance and microlensing hyperparameters are not biased by
    the degrees of freedom absorbed by linear nuisance basis functions.
    """
    # tinygp's solver.solve_triangular solves L^{-1} X where K = L L^T
    k_inv_phi = gp.solver.solve_triangular(design)
    k_inv_y = gp.solver.solve_triangular(y[:, None])[:, 0]

    # Normal equations in whitened space: (Phi^T K^-1 Phi) beta = Phi^T K^-1 y
    p_dim = design.shape[1]
    gram = k_inv_phi.T @ k_inv_phi + 1e-10 * jnp.eye(p_dim)
    rhs = k_inv_phi.T @ k_inv_y
    beta_hat = jnp.linalg.solve(gram, rhs)

    resid = y - design @ beta_hat
    _, logdet_gram = jnp.linalg.slogdet(gram)
    return gp.log_probability(resid) - 0.5 * logdet_gram + 0.5 * p_dim * jnp.log(2.0 * jnp.pi)


def _profile_delay_uncertainty_1d(
    log_like_fn,
    best_params: np.ndarray,
    best_delay: float,
    bounds: list[tuple[float, float]],
    delay_min_days: float,
    delay_max_days: float,
    cond_err: float,
    ll_peak: float,
) -> float:
    """Compute local profile-likelihood 1-sigma delay uncertainty by re-optimizing nuisance parameters.

    Evaluates a focused 11-point window around `best_delay`, re-optimizing the GP hyperparameters
    at each fixed delay via warm-started L-BFGS-B, and returns `max(cond_err, profile_err)` so
    correlations between delay and (tau, sigma_micro, tau_micro) are always propagated.
    """
    step_base = float(np.clip(cond_err if np.isfinite(cond_err) and cond_err > 0 else 4.0, 1.5, 25.0))
    offsets = np.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0], dtype=np.float64)
    d_pts = np.unique(np.clip(best_delay + offsets * step_base, delay_min_days, delay_max_days))
    if len(d_pts) < 3:
        return cond_err

    vg_nuis = jax.jit(jax.value_and_grad(lambda p, d: -log_like_fn(p, d)))
    prof_vals = np.empty(len(d_pts), dtype=np.float64)
    for idx, d_val in enumerate(d_pts):
        if abs(d_val - best_delay) < 1e-6:
            prof_vals[idx] = ll_peak
            continue
        d_jnp = jnp.asarray(float(d_val))

        def _obj_nuis(p: np.ndarray, d_arr=d_jnp) -> tuple[float, np.ndarray]:
            v, g = vg_nuis(jnp.asarray(p), d_arr)
            return float(v), np.asarray(g, dtype=np.float64)

        res_p = optimize.minimize(
            _obj_nuis,
            best_params,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 60},
        )
        prof_vals[idx] = -float(res_p.fun)

    prof_err = _estimate_curvature_uncertainty(d_pts, prof_vals, best_delay)
    if np.isfinite(prof_err) and np.isfinite(cond_err):
        return float(max(cond_err, prof_err))
    return float(prof_err) if np.isfinite(prof_err) else cond_err


def _estimate_joint_delay_covariance(
    vg_coupled,
    best_theta: np.ndarray,
    n_delays: int,
    cond_errs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate full (n_delays, n_delays) marginal delay covariance from the joint Hessian at best_theta.

    Uses central finite differences of the JIT-compiled negative log-likelihood gradient to build the
    exact full parameter Hessian H = -d^2 ln L / dtheta^2, then extracts the marginal delay block
    Sigma_dt = (H^{-1})_{dt, dt}. Falls back safely to diag(cond_errs^2) if H is ill-conditioned.
    """
    n_dim = len(best_theta)
    hess = np.zeros((n_dim, n_dim), dtype=np.float64)
    n_nuis = n_dim - n_delays
    for k in range(n_dim):
        eps = 1e-3 if k < n_nuis else 0.25
        tp = best_theta.copy()
        tm = best_theta.copy()
        tp[k] += eps
        tm[k] -= eps
        _, gp = vg_coupled(jnp.asarray(tp))
        _, gm = vg_coupled(jnp.asarray(tm))
        hess[:, k] = (np.asarray(gp, dtype=np.float64) - np.asarray(gm, dtype=np.float64)) / (2.0 * eps)

    hess = 0.5 * (hess + hess.T)
    try:
        eigvals, eigvecs = np.linalg.eigh(hess)
        eigvals_clipped = np.maximum(eigvals, 1e-5)
        cov_full = (eigvecs * (1.0 / eigvals_clipped)) @ eigvecs.T
        cov_dt = cov_full[-n_delays:, -n_delays:]
        cov_dt = 0.5 * (cov_dt + cov_dt.T)
        diag_std = np.sqrt(np.maximum(np.diag(cov_dt), 1e-6))
        scale = np.maximum(cond_errs / np.maximum(diag_std, 1e-6), 1.0)
        if np.any(scale > 1.0):
            cov_dt = cov_dt * np.outer(scale, scale)
            diag_std = np.sqrt(np.maximum(np.diag(cov_dt), 1e-6))
        if np.all(np.isfinite(cov_dt)) and np.all(diag_std < 300.0):
            return cov_dt, diag_std
    except np.linalg.LinAlgError:
        pass
    cov_fallback = np.diag(np.maximum(cond_errs, 0.5) ** 2)
    return cov_fallback, np.maximum(cond_errs, 0.5)


def _estimate_curvature_uncertainty(
    delay_grid: np.ndarray,
    profile_ll: np.ndarray,
    best_delay: float,
) -> float:
    """Estimate 1-sigma delay uncertainty taking the envelope of local curvature and Wilks profile widths."""
    estimates: list[float] = []
    idx = int(np.argmin(np.abs(delay_grid - best_delay)))
    if 0 < idx < len(delay_grid) - 1:
        dt = float(delay_grid[idx + 1] - delay_grid[idx])
        second_deriv = (profile_ll[idx + 1] - 2.0 * profile_ll[idx] + profile_ll[idx - 1]) / (dt**2)
        if second_deriv < -1e-6:
            estimates.append(float(np.sqrt(-1.0 / second_deriv)))
    peak_ll = float(np.max(profile_ll))
    above_1sig = delay_grid[profile_ll >= peak_ll - 0.5]
    if len(above_1sig) >= 2:
        estimates.append(float(max(0.5 * (above_1sig[-1] - above_1sig[0]), 0.5)))
    above_2sig = delay_grid[profile_ll >= peak_ll - 2.0]
    if len(above_2sig) >= 2:
        estimates.append(float(max(0.25 * (above_2sig[-1] - above_2sig[0]), 0.5)))
    return float(max(estimates)) if estimates else float("nan")


def clean_and_bin_lightcurve(
    lc_df: pd.DataFrame,
    *,
    mad_sigma: float = 5.0,
    max_err_mad_sigma: float = 8.0,
    bin_width_days: float = 0.5,
) -> pd.DataFrame:
    """Reject catastrophic single-epoch forced-photometry glitches and inverse-variance bin nightly.

    Per-(component, band) or per-band filtering:
    1. Drops non-finite values and non-positive uncertainties.
    2. Clips extreme uncertainty spikes (e.g., masked detector edges with err >> median_err).
    3. Clips MAD-scaled flux glitches (> mad_sigma * max(1.4826 * MAD(flux), 3 * median(flux_err)))
       so real multi-season quasar variability is preserved while 20-sigma single-epoch glitches
       (such as the -275,650 nJy spike identified in Cohort 3B control calibration) are removed.
    4. Inverse-variance weights intra-night exposures into bins of width `bin_width_days`.
    """
    required = {"mjd", "flux", "flux_err", "band"}
    missing = required - set(lc_df.columns)
    if missing:
        raise ValueError(f"lc_df missing required columns: {sorted(missing)}")

    df = lc_df.dropna(subset=["mjd", "flux", "flux_err", "band"]).copy()
    df["mjd"] = df["mjd"].astype(float)
    df["flux"] = df["flux"].astype(float)
    df["flux_err"] = df["flux_err"].astype(float)
    df = df[
        np.isfinite(df["mjd"])
        & np.isfinite(df["flux"])
        & np.isfinite(df["flux_err"])
        & (df["flux_err"] > 0.0)
    ]
    if df.empty:
        return df.reset_index(drop=True)

    has_comp = "component" in df.columns
    group_cols = ["component", "band"] if has_comp else ["band"]

    cleaned_groups: list[pd.DataFrame] = []
    for _, grp in df.groupby(group_cols, sort=False):
        g = grp.copy()
        if len(g) >= 5 and mad_sigma > 0:
            err_vals = g["flux_err"].to_numpy(dtype=float)
            err_med = float(np.median(err_vals))
            err_mad = float(1.4826 * np.median(np.abs(err_vals - err_med)))
            err_cap = err_med + max_err_mad_sigma * max(err_mad, 0.5 * err_med)
            g = g[g["flux_err"] <= err_cap]

        if len(g) >= 5 and mad_sigma > 0:
            f_vals = g["flux"].to_numpy(dtype=float)
            e_med = float(np.median(g["flux_err"].to_numpy(dtype=float)))
            f_med = float(np.median(f_vals))
            f_mad = float(1.4826 * np.median(np.abs(f_vals - f_med)))
            robust_scale = max(f_mad, 3.0 * e_med, 1e-6)
            g = g[np.abs(g["flux"] - f_med) <= mad_sigma * robust_scale]

        if not g.empty:
            cleaned_groups.append(g)

    if not cleaned_groups:
        return df.iloc[0:0].reset_index(drop=True)

    clean_df = pd.concat(cleaned_groups, ignore_index=True)
    if bin_width_days <= 0.0:
        return clean_df.sort_values("mjd").reset_index(drop=True)

    clean_df["_night_bin"] = np.floor(clean_df["mjd"].to_numpy(dtype=float) / bin_width_days).astype(np.int64)
    bin_cols = [*group_cols, "_night_bin"]
    binned_rows: list[dict] = []
    for keys, bgrp in clean_df.groupby(bin_cols, sort=False):
        w = 1.0 / np.square(bgrp["flux_err"].to_numpy(dtype=float))
        w_sum = float(np.sum(w))
        mjd_mean = float(np.sum(w * bgrp["mjd"].to_numpy(dtype=float)) / w_sum)
        flux_mean = float(np.sum(w * bgrp["flux"].to_numpy(dtype=float)) / w_sum)
        err_binned = float(np.sqrt(1.0 / w_sum))
        rec: dict[str, object] = {
            "mjd": mjd_mean,
            "flux": flux_mean,
            "flux_err": err_binned,
            "band": str(keys[1] if has_comp else keys[0]),
        }
        if has_comp:
            rec["component"] = str(keys[0])
        binned_rows.append(rec)

    return pd.DataFrame(binned_rows).sort_values("mjd").reset_index(drop=True)


def fit_resolved_multiband_drw(
    lc_df: pd.DataFrame,
    *,
    delay_min_days: float = -120.0,
    delay_max_days: float = 120.0,
    delay_grid_steps: int = 241,
    tau_min_days: float = 10.0,
    tau_max_days: float = 2000.0,
    microlensing_poly_order: int = 1,
    initial_flux_ratio: float | None = None,
    use_mag_space: bool = True,
) -> TimeDelayFitResult:
    """Fit a joint multi-band DRW time-delay model to resolved A & B component light curves.

    Required columns in `lc_df`: `mjd`, `flux`, `flux_err`, `band`, `component` ('A' or 'B').
    When `use_mag_space=True` (default), transforms positive fluxes to relative magnitudes
    `m = -2.5 log10(F)` so the DRW is log-normal in flux and microlensing is multiplicative.
    """
    required = {"mjd", "flux", "flux_err", "band", "component"}
    missing = required - set(lc_df.columns)
    if missing:
        raise ValueError(f"lc_df missing required columns: {sorted(missing)}")

    df = lc_df.dropna(subset=["mjd", "flux", "flux_err", "band", "component"]).copy()
    df = df[df["component"].isin(["A", "B"])].sort_values("mjd").reset_index(drop=True)
    if use_mag_space:
        df = df[df["flux"] > 0.0].reset_index(drop=True)
    if len(df) < 8 or df["component"].nunique() < 2:
        raise ValueError("Need at least 8 total epochs spanning both components A and B.")

    bands = sorted(df["band"].astype(str).unique().tolist())
    band_to_idx = {b: i for i, b in enumerate(bands)}
    n_bands = len(bands)

    t_raw = df["mjd"].to_numpy(dtype=np.float64)
    t0 = float(np.median(t_raw))
    t_centered = t_raw - t0
    t_scale = max(float(np.ptp(t_centered)) / 2.0, 1.0)
    t_norm = t_centered / t_scale

    f_raw = df["flux"].to_numpy(dtype=np.float64)
    f_err_raw = df["flux_err"].to_numpy(dtype=np.float64)
    if use_mag_space:
        y_raw, y_err_raw = _flux_to_mag_space(f_raw, f_err_raw)
    else:
        y_raw, y_err_raw = f_raw, f_err_raw
    comp_idx_np = (df["component"] == "B").to_numpy(dtype=np.int32)
    band_idx_np = df["band"].astype(str).map(band_to_idx).to_numpy(dtype=np.int32)

    band_scales = _compute_per_band_scales(y_raw, y_err_raw, comp_idx_np, band_idx_np, n_bands)
    obs_scales = band_scales[band_idx_np]
    y = jnp.asarray(y_raw / obs_scales)
    yerr2 = jnp.asarray((y_err_raw / obs_scales) ** 2)
    design_np = _build_design_matrix(
        t_norm,
        comp_idx_np,
        band_idx_np,
        n_bands,
        include_second_component=True,
        microlensing_poly_order=microlensing_poly_order,
    )

    X = (jnp.asarray(t_centered), jnp.asarray(comp_idx_np), jnp.asarray(band_idx_np))
    design = jnp.asarray(design_np)

    @jax.jit
    def log_like_coupled(params: jax.Array, delay: jax.Array) -> jax.Array:
        tau = jnp.exp(params[0])
        flux_ratio = jnp.exp(params[1])
        jitter = jnp.exp(params[2])
        band_amps = jnp.exp(params[3 : 3 + n_bands])
        kernel = DelayedMultiBandDRWKernel(
            tau=tau,
            band_amps=band_amps,
            flux_ratio=flux_ratio,
            delay=delay,
            coupled=True,
        )
        gp = GaussianProcess(kernel, X, diag=yerr2 + jitter**2)
        return _gls_profiled_log_likelihood(gp, y, design)

    @jax.jit
    def log_like_null(params: jax.Array) -> jax.Array:
        tau = jnp.exp(params[0])
        flux_ratio = jnp.exp(params[1])
        jitter = jnp.exp(params[2])
        band_amps = jnp.exp(params[3 : 3 + n_bands])
        kernel = DelayedMultiBandDRWKernel(
            tau=tau,
            band_amps=band_amps,
            flux_ratio=flux_ratio,
            delay=jnp.asarray(0.0),
            coupled=False,
        )
        gp = GaussianProcess(kernel, X, diag=yerr2 + jitter**2)
        return _gls_profiled_log_likelihood(gp, y, design)

    # Fit null (uncoupled A & B) model first to initialize DRW hyperparameters cleanly
    if use_mag_space:
        r0 = 1.0
    else:
        r0 = float(initial_flux_ratio) if (initial_flux_ratio is not None and initial_flux_ratio > 0) else 0.7
    p0 = np.concatenate(
        [
            [np.log(120.0), np.log(r0), np.log(0.02)],
            np.zeros(n_bands, dtype=np.float64),
        ]
    )
    bounds = [
        (np.log(tau_min_days), np.log(tau_max_days)),
        (np.log(0.05), np.log(5.0)),
        (np.log(1e-4), np.log(2.0)),
    ] + [(np.log(0.05), np.log(20.0))] * n_bands

    val_and_grad_null = jax.jit(jax.value_and_grad(lambda p: -log_like_null(p)))

    def obj_null(p: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = val_and_grad_null(jnp.asarray(p))
        return float(val), np.asarray(grad, dtype=np.float64)

    res_null = optimize.minimize(obj_null, p0, method="L-BFGS-B", jac=True, bounds=bounds)
    ll_null = -float(res_null.fun)
    p_init = res_null.x.copy()

    # Vectorized coarse scan over candidate cosmological time delays delta_t
    delay_grid = np.linspace(delay_min_days, delay_max_days, delay_grid_steps, dtype=np.float64)
    scan_fn = jax.jit(jax.vmap(lambda d: log_like_coupled(jnp.asarray(p_init), d)))
    profile_ll = np.asarray(scan_fn(jnp.asarray(delay_grid)), dtype=np.float64)

    # Jointly polish top 3 local peaks (continuous delay + hyperparameters)
    top_indices = np.argsort(profile_ll)[-5:][::-1]
    candidate_peaks: list[float] = []
    for idx in top_indices:
        d_cand = float(delay_grid[idx])
        if all(abs(d_cand - prev) > 5.0 for prev in candidate_peaks):
            candidate_peaks.append(d_cand)
        if len(candidate_peaks) == 3:
            break

    val_and_grad_full = jax.jit(
        jax.value_and_grad(lambda theta: -log_like_coupled(theta[:-1], theta[-1]))
    )

    def obj_full(theta: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = val_and_grad_full(jnp.asarray(theta))
        return float(val), np.asarray(grad, dtype=np.float64)

    best_res = None
    for d_start in candidate_peaks:
        theta0 = np.append(p_init, d_start)
        full_bounds = bounds + [(delay_min_days, delay_max_days)]
        res = optimize.minimize(obj_full, theta0, method="L-BFGS-B", jac=True, bounds=full_bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    assert best_res is not None
    best_params = best_res.x[:-1]
    best_delay = float(best_res.x[-1])
    ll_lensed = -float(best_res.fun)

    # Re-evaluate clean profile curve at the best-fit DRW hyperparameters + local profile re-opt error
    scan_best = jax.jit(jax.vmap(lambda d: log_like_coupled(jnp.asarray(best_params), d)))
    profile_ll_best = np.asarray(scan_best(jnp.asarray(delay_grid)), dtype=np.float64)
    cond_err = _estimate_curvature_uncertainty(delay_grid, profile_ll_best, best_delay)
    delay_err = _profile_delay_uncertainty_1d(
        log_like_coupled,
        best_params,
        best_delay,
        bounds,
        delay_min_days,
        delay_max_days,
        cond_err,
        ll_lensed,
    )

    # Lensed model adds 1 nonlinear degree of freedom (delta_t) relative to uncoupled H0
    delta_ll = ll_lensed - ll_null
    delta_bic = 2.0 * delta_ll - np.log(len(df))

    band_amps = {
        band: float(np.exp(best_params[3 + i]) * band_scales[i])
        for i, band in enumerate(bands)
    }
    tau_fit = float(np.exp(best_params[0]))
    flux_ratio_fit = float(np.exp(best_params[1]))
    hit_delay = bool(abs(best_delay - delay_min_days) <= 1.0 or abs(best_delay - delay_max_days) <= 1.0)
    hit_tau = bool(tau_fit <= tau_min_days * 1.02 or tau_fit >= tau_max_days * 0.98)
    hit_ratio = bool(flux_ratio_fit <= 0.05 * 1.02 or flux_ratio_fit >= 5.0 * 0.98)
    return TimeDelayFitResult(
        mode="resolved_pair",
        delay_days=best_delay,
        delay_err_days=delay_err,
        tau_days=tau_fit,
        flux_ratio=flux_ratio_fit,
        band_amplitudes=band_amps,
        log_likelihood_lensed=ll_lensed,
        log_likelihood_null=ll_null,
        delta_log_likelihood=float(delta_ll),
        delta_bic=float(delta_bic),
        n_epochs=int(len(df)),
        delay_grid=delay_grid,
        profile_log_likelihood=profile_ll_best,
        hit_delay_bound=hit_delay,
        hit_tau_bound=hit_tau,
        hit_flux_ratio_bound=hit_ratio,
        is_interior_optimum=not (hit_delay or hit_tau or hit_ratio),
    )


def fit_microlensed_multiband_drw(
    lc_df: pd.DataFrame,
    *,
    delay_min_days: float = -600.0,
    delay_max_days: float = 600.0,
    delay_grid_steps: int = 601,
    tau_min_days: float = 15.0,
    tau_max_days: float = 2500.0,
    tau_micro_min_days: float = 220.0,
    tau_micro_max_days: float = 3000.0,
    microlensing_poly_order: int = 1,
    initial_flux_ratio: float | None = None,
    use_mag_space: bool = True,
) -> TimeDelayFitResult:
    """Fit a joint multi-band DRW + smooth Matérn-5/2 stochastic microlensing GP across surveys.

    Designed for long multi-survey baselines (e.g. 12-year Gaia DR4 G + Vera C. Rubin ugrizy)
    where slow stellar microlensing caustics modulate Component B while fast intrinsic AGN
    variations correlate across A and B at cosmological lag `delay_days`.
    Uses `microlensing_poly_order=1` by default so M1_STATIC_DRW is strictly nested inside
    M2_MICROLENSED at sigma_micro -> 0 (delta_k = 2).
    """
    required = {"mjd", "flux", "flux_err", "band", "component"}
    missing = required - set(lc_df.columns)
    if missing:
        raise ValueError(f"lc_df missing required columns: {sorted(missing)}")

    df = lc_df.dropna(subset=["mjd", "flux", "flux_err", "band", "component"]).copy()
    df = df[df["component"].isin(["A", "B"])].sort_values("mjd").reset_index(drop=True)
    if use_mag_space:
        df = df[df["flux"] > 0.0].reset_index(drop=True)
    if len(df) < 8 or df["component"].nunique() < 2:
        raise ValueError("Need at least 8 total epochs spanning both components A and B.")

    bands = sorted(df["band"].astype(str).unique().tolist())
    band_to_idx = {b: i for i, b in enumerate(bands)}
    n_bands = len(bands)

    t_raw = df["mjd"].to_numpy(dtype=np.float64)
    t0 = float(np.median(t_raw))
    t_centered = t_raw - t0
    t_scale = max(float(np.ptp(t_centered)) / 2.0, 1.0)
    t_norm = t_centered / t_scale

    f_raw = df["flux"].to_numpy(dtype=np.float64)
    f_err_raw = df["flux_err"].to_numpy(dtype=np.float64)
    if use_mag_space:
        y_raw, y_err_raw = _flux_to_mag_space(f_raw, f_err_raw)
    else:
        y_raw, y_err_raw = f_raw, f_err_raw
    comp_idx_np = (df["component"] == "B").to_numpy(dtype=np.int32)
    band_idx_np = df["band"].astype(str).map(band_to_idx).to_numpy(dtype=np.int32)

    band_scales = _compute_per_band_scales(y_raw, y_err_raw, comp_idx_np, band_idx_np, n_bands)
    obs_scales = band_scales[band_idx_np]
    y = jnp.asarray(y_raw / obs_scales)
    yerr2 = jnp.asarray((y_err_raw / obs_scales) ** 2)

    design_np = _build_design_matrix(
        t_norm,
        comp_idx_np,
        band_idx_np,
        n_bands,
        include_second_component=True,
        microlensing_poly_order=microlensing_poly_order,
    )
    X = (jnp.asarray(t_centered), jnp.asarray(comp_idx_np), jnp.asarray(band_idx_np))
    design = jnp.asarray(design_np)

    # params = [log_tau, log_r, log_jitter, log_sigma_micro, log_tau_micro, log_band_amps...]
    @jax.jit
    def log_like_coupled(params: jax.Array, delay: jax.Array) -> jax.Array:
        tau = jnp.exp(params[0])
        flux_ratio = jnp.exp(params[1])
        jitter = jnp.exp(params[2])
        sigma_micro = jnp.exp(params[3])
        tau_micro = jnp.exp(params[4])
        band_amps = jnp.exp(params[5 : 5 + n_bands])
        kernel = MicrolensedMultiBandDRWKernel(
            tau=tau,
            band_amps=band_amps,
            flux_ratio=flux_ratio,
            delay=delay,
            sigma_micro=sigma_micro,
            tau_micro=tau_micro,
            coupled=True,
        )
        gp = GaussianProcess(kernel, X, diag=yerr2 + jitter**2)
        return _gls_profiled_log_likelihood(gp, y, design)

    @jax.jit
    def log_like_null(params: jax.Array) -> jax.Array:
        tau = jnp.exp(params[0])
        flux_ratio = jnp.exp(params[1])
        jitter = jnp.exp(params[2])
        sigma_micro = jnp.exp(params[3])
        tau_micro = jnp.exp(params[4])
        band_amps = jnp.exp(params[5 : 5 + n_bands])
        kernel = MicrolensedMultiBandDRWKernel(
            tau=tau,
            band_amps=band_amps,
            flux_ratio=flux_ratio,
            delay=jnp.asarray(0.0),
            sigma_micro=sigma_micro,
            tau_micro=tau_micro,
            coupled=False,
        )
        gp = GaussianProcess(kernel, X, diag=yerr2 + jitter**2)
        return _gls_profiled_log_likelihood(gp, y, design)

    if use_mag_space:
        r0 = 1.0
    else:
        r0 = float(np.clip(initial_flux_ratio if (initial_flux_ratio and initial_flux_ratio > 0) else 0.75, 0.1, 3.0))
    bounds = [
        (np.log(tau_min_days), np.log(tau_max_days)),
        (np.log(0.05), np.log(5.0)),
        (np.log(1e-4), np.log(2.0)),
        (np.log(1e-3), np.log(2.5)),
        (np.log(tau_micro_min_days), np.log(tau_micro_max_days)),
    ] + [(np.log(0.05), np.log(20.0))] * n_bands

    val_and_grad_null = jax.jit(jax.value_and_grad(lambda p: -log_like_null(p)))

    def obj_null(p: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = val_and_grad_null(jnp.asarray(p))
        return float(val), np.asarray(grad, dtype=np.float64)

    null_starts = [
        np.concatenate([[np.log(150.0), np.log(r0), np.log(0.02), np.log(0.02), np.log(max(tau_micro_min_days, 500.0))], np.zeros(n_bands)]),
        np.concatenate([[np.log(120.0), np.log(r0), np.log(0.02), np.log(0.60), np.log(max(tau_micro_min_days, 500.0))], np.zeros(n_bands)]),
    ]
    best_null = None
    for p_start in null_starts:
        res_n = optimize.minimize(obj_null, p_start, method="L-BFGS-B", jac=True, bounds=bounds)
        if best_null is None or res_n.fun < best_null.fun:
            best_null = res_n
    assert best_null is not None
    ll_null = -float(best_null.fun)
    p_null = best_null.x.copy()

    # Coarse scan over two seeds: (1) H0 optimum and (2) active microlensing seed so caustic-modulated
    # peaks are cleanly surfaced alongside unmicrolensed peaks.
    p_micro_seed = p_null.copy()
    p_micro_seed[0] = np.clip(np.log(120.0), bounds[0][0], bounds[0][1])
    p_micro_seed[1] = np.clip(np.log(r0), bounds[1][0], bounds[1][1])
    p_micro_seed[3] = np.clip(np.log(max(float(np.exp(p_null[3])), 0.65 * r0)), bounds[3][0], bounds[3][1])
    p_micro_seed[4] = np.clip(np.log(max(tau_micro_min_days, 450.0)), bounds[4][0], bounds[4][1])

    delay_grid = np.linspace(delay_min_days, delay_max_days, delay_grid_steps, dtype=np.float64)
    scan_1 = jax.jit(jax.vmap(lambda d: log_like_coupled(jnp.asarray(p_null), d)))
    scan_2 = jax.jit(jax.vmap(lambda d: log_like_coupled(jnp.asarray(p_micro_seed), d)))
    prof_1 = np.asarray(scan_1(jnp.asarray(delay_grid)), dtype=np.float64)
    prof_2 = np.asarray(scan_2(jnp.asarray(delay_grid)), dtype=np.float64)
    prof_env = np.maximum(prof_1, prof_2)

    # Prefer strict interior local maxima over boundary walls where survey overlap drops
    is_local_max = np.zeros(len(prof_env), dtype=bool)
    if len(prof_env) >= 3:
        is_local_max[1:-1] = (prof_env[1:-1] >= prof_env[:-2]) & (prof_env[1:-1] >= prof_env[2:])
    interior_idx = np.where(is_local_max)[0]
    ordered_idx = (
        interior_idx[np.argsort(prof_env[interior_idx])[::-1]]
        if len(interior_idx) > 0
        else np.argsort(prof_env)[::-1]
    )

    candidate_peaks: list[tuple[float, np.ndarray]] = []
    for idx in ordered_idx:
        d_cand = float(delay_grid[idx])
        if all(abs(d_cand - prev_d) > 10.0 for prev_d, _ in candidate_peaks):
            seed_vec = p_micro_seed if prof_2[idx] >= prof_1[idx] else p_null
            candidate_peaks.append((d_cand, seed_vec))
        if len(candidate_peaks) == 4:
            break

    val_and_grad_full = jax.jit(
        jax.value_and_grad(lambda theta: -log_like_coupled(theta[:-1], theta[-1]))
    )

    def obj_full(theta: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = val_and_grad_full(jnp.asarray(theta))
        return float(val), np.asarray(grad, dtype=np.float64)

    best_res = None
    full_bounds = bounds + [(delay_min_days, delay_max_days)]
    for d_start, seed_p in candidate_peaks:
        for base_p in (seed_p, p_micro_seed):
            res = optimize.minimize(
                obj_full,
                np.append(base_p, d_start),
                method="L-BFGS-B",
                jac=True,
                bounds=full_bounds,
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

    assert best_res is not None
    best_params = best_res.x[:-1]
    best_delay = float(best_res.x[-1])
    ll_lensed = -float(best_res.fun)

    scan_best = jax.jit(jax.vmap(lambda d: log_like_coupled(jnp.asarray(best_params), d)))
    profile_ll_best = np.asarray(scan_best(jnp.asarray(delay_grid)), dtype=np.float64)
    cond_err = _estimate_curvature_uncertainty(delay_grid, profile_ll_best, best_delay)
    delay_err = _profile_delay_uncertainty_1d(
        log_like_coupled,
        best_params,
        best_delay,
        bounds,
        delay_min_days,
        delay_max_days,
        cond_err,
        ll_lensed,
    )

    # Matched-marginal coupling test: H1_Mat52 vs H0_Mat52 differs by 1 parameter (delay)
    delta_ll = ll_lensed - ll_null
    delta_bic = 2.0 * delta_ll - np.log(len(df))

    band_amps = {
        band: float(np.exp(best_params[5 + i]) * band_scales[i])
        for i, band in enumerate(bands)
    }
    tau_fit = float(np.exp(best_params[0]))
    flux_ratio_fit = float(np.exp(best_params[1]))
    sigma_micro_fit = float(np.exp(best_params[3]))
    tau_micro_fit = float(np.exp(best_params[4]))

    hit_delay = bool(abs(best_delay - delay_min_days) <= 1.0 or abs(best_delay - delay_max_days) <= 1.0)
    hit_tau = bool(tau_fit <= tau_min_days * 1.02 or tau_fit >= tau_max_days * 0.98)
    hit_ratio = bool(flux_ratio_fit <= 0.05 * 1.02 or flux_ratio_fit >= 5.0 * 0.98)
    hit_sigma_micro = bool(sigma_micro_fit >= 2.5 * 0.98)
    return TimeDelayFitResult(
        mode="microlensed_joint_pair",
        delay_days=best_delay,
        delay_err_days=delay_err,
        tau_days=tau_fit,
        flux_ratio=flux_ratio_fit,
        band_amplitudes=band_amps,
        log_likelihood_lensed=ll_lensed,
        log_likelihood_null=ll_null,
        delta_log_likelihood=float(delta_ll),
        delta_bic=float(delta_bic),
        n_epochs=int(len(df)),
        delay_grid=delay_grid,
        profile_log_likelihood=profile_ll_best,
        hit_delay_bound=hit_delay,
        hit_tau_bound=hit_tau,
        hit_flux_ratio_bound=hit_ratio,
        is_interior_optimum=not (hit_delay or hit_tau or hit_ratio or hit_sigma_micro),
        sigma_micro=sigma_micro_fit,
        tau_micro_days=tau_micro_fit,
    )


def predict_microlensing_component(
    lc_df: pd.DataFrame,
    fit_res: TimeDelayFitResult,
    *,
    target_band: str = "G",
    t_eval: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact GP posterior conditional expectation of the smooth Matérn-5/2 microlensing curve on B.

    Returns `(t_grid, micro_mean_flux, micro_std_flux)` in the physical flux units of `target_band`
    at Component B's unshifted observation times (or `t_eval` if provided).
    """
    df = lc_df.dropna(subset=["mjd", "flux", "flux_err", "band", "component"]).copy()
    df = df[df["component"].isin(["A", "B"])].sort_values("mjd").reset_index(drop=True)
    bands = sorted(df["band"].astype(str).unique().tolist())
    if target_band not in bands:
        target_band = bands[0]
    b_target = bands.index(target_band)

    t_raw = df["mjd"].to_numpy(dtype=np.float64)
    t0 = float(np.median(t_raw))
    t_centered = t_raw - t0
    y_raw = df["flux"].to_numpy(dtype=np.float64)
    y_err_raw = df["flux_err"].to_numpy(dtype=np.float64)
    comp_np = (df["component"] == "B").to_numpy(dtype=np.int32)
    band_np = df["band"].astype(str).map({b: i for i, b in enumerate(bands)}).to_numpy(dtype=np.int32)

    band_scales = _compute_per_band_scales(y_raw, y_err_raw, comp_np, band_np, len(bands))
    obs_scales = band_scales[band_np]
    y_norm = y_raw / obs_scales
    yerr2_norm = (y_err_raw / obs_scales) ** 2

    design_np = _build_design_matrix(
        t_centered / max(float(np.ptp(t_centered)) / 2.0, 1.0),
        comp_np,
        band_np,
        len(bands),
        include_second_component=True,
        microlensing_poly_order=0,
    )
    band_amps_norm = np.array(
        [fit_res.band_amplitudes.get(b, band_scales[i]) / band_scales[i] for i, b in enumerate(bands)],
        dtype=np.float64,
    )

    kernel = MicrolensedMultiBandDRWKernel(
        tau=jnp.asarray(fit_res.tau_days),
        band_amps=jnp.asarray(band_amps_norm),
        flux_ratio=jnp.asarray(fit_res.flux_ratio),
        delay=jnp.asarray(fit_res.delay_days),
        sigma_micro=jnp.asarray(max(fit_res.sigma_micro, 1e-5)),
        tau_micro=jnp.asarray(fit_res.tau_micro_days if np.isfinite(fit_res.tau_micro_days) else 500.0),
        coupled=True,
    )
    X = (jnp.asarray(t_centered), jnp.asarray(comp_np), jnp.asarray(band_np))
    gp = GaussianProcess(kernel, X, diag=jnp.asarray(yerr2_norm + 0.02**2))
    k_inv_phi = np.asarray(gp.solver.solve_triangular(jnp.asarray(design_np)))
    k_inv_y = np.asarray(gp.solver.solve_triangular(jnp.asarray(y_norm[:, None]))[:, 0])
    beta_hat = np.linalg.solve(k_inv_phi.T @ k_inv_phi + 1e-10 * np.eye(design_np.shape[1]), k_inv_phi.T @ k_inv_y)
    resid_norm = y_norm - design_np @ beta_hat
    alpha = np.asarray(
        gp.solver.solve_triangular(
            gp.solver.solve_triangular(jnp.asarray(resid_norm[:, None])), transpose=True
        )[:, 0]
    )

    if t_eval is None:
        mask_b = (comp_np == 1) & (band_np == b_target)
        t_grid = t_raw[mask_b] if np.any(mask_b) else np.linspace(t_raw.min(), t_raw.max(), 80)
    else:
        t_grid = np.asarray(t_eval, dtype=np.float64)
    tc_grid = t_grid - t0

    dt_cross = np.abs(tc_grid[:, None] - t_centered[None, :])
    r_mat = np.sqrt(5.0) * dt_cross / max(float(fit_res.tau_micro_days), 1.0)
    a_eval = band_amps_norm[b_target]
    a_obs = band_amps_norm[band_np]
    is_b_obs = (comp_np == 1).astype(np.float64)
    k_cross = (
        (fit_res.sigma_micro**2)
        * a_eval
        * a_obs[None, :]
        * is_b_obs[None, :]
        * (1.0 + r_mat + (r_mat**2) / 3.0)
        * np.exp(-r_mat)
    )

    mean_norm = k_cross @ alpha
    v = np.asarray(gp.solver.solve_triangular(jnp.asarray(k_cross.T)))
    prior_var = (fit_res.sigma_micro**2) * (a_eval**2)
    post_var = np.maximum(prior_var - np.sum(v**2, axis=0), 0.0)
    scale_target = band_scales[b_target]
    return t_grid, mean_norm * scale_target, np.sqrt(post_var) * scale_target


def fit_blended_echo_drw(
    lc_df: pd.DataFrame,
    *,
    gaia_flux_ratio: float,
    delay_min_days: float = 5.0,
    delay_max_days: float = 120.0,
    delay_grid_steps: int = 231,
    tau_min_days: float = 10.0,
    tau_max_days: float = 2000.0,
) -> TimeDelayFitResult:
    """Fit a multi-band delayed-mixture DRW to a spatially blended Rubin light curve.

    Uses Gaia DR4's exact space-measured flux ratio f_B / f_A as the echo amplitude ratio,
    comparing H1 (lensed echo at delay > 0) against H0 (single unlensed DRW quasar).
    Required columns in `lc_df`: `mjd`, `flux`, `flux_err`, `band`.
    """
    required = {"mjd", "flux", "flux_err", "band"}
    missing = required - set(lc_df.columns)
    if missing:
        raise ValueError(f"lc_df missing required columns: {sorted(missing)}")
    if not (0.0 < gaia_flux_ratio <= 1.5):
        raise ValueError("gaia_flux_ratio must be in (0, 1.5].")

    df = lc_df.dropna(subset=["mjd", "flux", "flux_err", "band"]).sort_values("mjd").reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("Need at least 10 epochs for blended delayed-mixture DRW inference.")

    bands = sorted(df["band"].astype(str).unique().tolist())
    band_to_idx = {b: i for i, b in enumerate(bands)}
    n_bands = len(bands)

    t_raw = df["mjd"].to_numpy(dtype=np.float64)
    t_centered = t_raw - float(np.median(t_raw))
    t_norm = t_centered / max(float(np.ptp(t_centered)) / 2.0, 1.0)

    y_raw = df["flux"].to_numpy(dtype=np.float64)
    y_err_raw = df["flux_err"].to_numpy(dtype=np.float64)
    flux_scale = float(np.std(y_raw)) or 1.0
    y = jnp.asarray(y_raw / flux_scale)
    yerr2 = jnp.asarray((y_err_raw / flux_scale) ** 2)

    band_idx_np = df["band"].astype(str).map(band_to_idx).to_numpy(dtype=np.int32)
    comp_zeros = np.zeros(len(df), dtype=np.int32)
    design = jnp.asarray(
        _build_design_matrix(
            t_norm,
            comp_zeros,
            band_idx_np,
            n_bands,
            include_second_component=False,
            microlensing_poly_order=0,
        )
    )
    X = (jnp.asarray(t_centered), jnp.asarray(band_idx_np))
    r_fixed = jnp.asarray(float(gaia_flux_ratio))

    @jax.jit
    def log_like_blend(params: jax.Array, delay: jax.Array, flux_ratio: jax.Array) -> jax.Array:
        tau = jnp.exp(params[0])
        jitter = jnp.exp(params[1])
        band_amps = jnp.exp(params[2 : 2 + n_bands])
        kernel = BlendedEchoDRWKernel(
            tau=tau,
            band_amps=band_amps,
            flux_ratio=flux_ratio,
            delay=delay,
        )
        gp = GaussianProcess(kernel, X, diag=yerr2 + jitter**2)
        return _gls_profiled_log_likelihood(gp, y, design)

    p0 = np.concatenate([[np.log(120.0), np.log(0.02)], np.zeros(n_bands, dtype=np.float64)])
    bounds = [
        (np.log(tau_min_days), np.log(tau_max_days)),
        (np.log(1e-4), np.log(2.0)),
    ] + [(np.log(0.05), np.log(20.0))] * n_bands

    val_and_grad_null = jax.jit(
        jax.value_and_grad(lambda p: -log_like_blend(p, jnp.asarray(0.0), jnp.asarray(0.0)))
    )

    def obj_null(p: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = val_and_grad_null(jnp.asarray(p))
        return float(val), np.asarray(grad, dtype=np.float64)

    res_null = optimize.minimize(obj_null, p0, method="L-BFGS-B", jac=True, bounds=bounds)
    ll_null = -float(res_null.fun)
    p_init = res_null.x.copy()

    # Profile scan over positive delays (symmetric under sign flip in pure blended flux)
    delay_grid = np.linspace(delay_min_days, delay_max_days, delay_grid_steps, dtype=np.float64)
    scan_fn = jax.jit(jax.vmap(lambda d: log_like_blend(jnp.asarray(p_init), d, r_fixed)))
    profile_ll = np.asarray(scan_fn(jnp.asarray(delay_grid)), dtype=np.float64)

    best_idx = int(np.argmax(profile_ll))
    d_start = float(delay_grid[best_idx])

    val_and_grad_echo = jax.jit(
        jax.value_and_grad(lambda theta: -log_like_blend(theta[:-1], theta[-1], r_fixed))
    )

    def obj_echo(theta: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = val_and_grad_echo(jnp.asarray(theta))
        return float(val), np.asarray(grad, dtype=np.float64)

    res_echo = optimize.minimize(
        obj_echo,
        np.append(p_init, d_start),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds + [(delay_min_days, delay_max_days)],
    )
    best_params = res_echo.x[:-1]
    best_delay = float(res_echo.x[-1])
    ll_lensed = -float(res_echo.fun)

    scan_best = jax.jit(jax.vmap(lambda d: log_like_blend(jnp.asarray(best_params), d, r_fixed)))
    profile_ll_best = np.asarray(scan_best(jnp.asarray(delay_grid)), dtype=np.float64)
    delay_err = _estimate_curvature_uncertainty(delay_grid, profile_ll_best, best_delay)

    delta_ll = ll_lensed - ll_null
    delta_bic = 2.0 * delta_ll - np.log(len(df))
    band_amps = {
        band: float(np.exp(best_params[2 + i]) * flux_scale)
        for i, band in enumerate(bands)
    }

    tau_fit = float(np.exp(best_params[0]))
    hit_delay = bool(abs(best_delay - delay_min_days) <= 1.0 or abs(best_delay - delay_max_days) <= 1.0)
    hit_tau = bool(tau_fit <= tau_min_days * 1.02 or tau_fit >= tau_max_days * 0.98)
    return TimeDelayFitResult(
        mode="blended_echo",
        delay_days=best_delay,
        delay_err_days=delay_err,
        tau_days=tau_fit,
        flux_ratio=float(gaia_flux_ratio),
        band_amplitudes=band_amps,
        log_likelihood_lensed=ll_lensed,
        log_likelihood_null=ll_null,
        delta_log_likelihood=float(delta_ll),
        delta_bic=float(delta_bic),
        n_epochs=int(len(df)),
        delay_grid=delay_grid,
        profile_log_likelihood=profile_ll_best,
        hit_delay_bound=hit_delay,
        hit_tau_bound=hit_tau,
        hit_flux_ratio_bound=False,
        is_interior_optimum=not (hit_delay or hit_tau),
    )


def simulate_lensed_multiband_lightcurve(
    *,
    true_delay_days: float = 35.0,
    tau_days: float = 120.0,
    flux_ratio: float = 0.65,
    bands: tuple[str, ...] = ("g", "r", "i"),
    n_epochs_per_band: int = 45,
    baseline_days: float = 420.0,
    noise_fraction: float = 0.08,
    microlensing_slope: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate exact multi-band DRW light curves for both resolved (A, B) and blended (A+B) tests.

    Returns (resolved_df, blended_df).
    """
    rng = np.random.default_rng(seed)
    band_amp_map = {"u": 1.35, "g": 1.15, "r": 1.0, "i": 0.85, "z": 0.72, "y": 0.65}
    band_base_flux = {"u": 650.0, "g": 900.0, "r": 1100.0, "i": 1250.0, "z": 1350.0, "y": 1400.0}

    # Build a dense latent time grid covering both A and delayed B epochs
    t_start = 60900.0
    obs_records: list[tuple[float, str]] = []
    for band in bands:
        mjds = np.sort(rng.uniform(t_start, t_start + baseline_days, size=n_epochs_per_band))
        for m in mjds:
            obs_records.append((float(m), band))

    unique_times = np.unique(
        np.concatenate(
            [
                np.array([r[0] for r in obs_records]),
                np.array([r[0] - true_delay_days for r in obs_records]),
            ]
        )
    )
    unique_times.sort()

    # Exact Markov Ornstein-Uhlenbeck (DRW) draw on irregularly spaced sorted times
    u = np.empty(len(unique_times), dtype=np.float64)
    u[0] = rng.normal(0.0, 1.0)
    for k in range(1, len(unique_times)):
        dt = unique_times[k] - unique_times[k - 1]
        phi = np.exp(-dt / tau_days)
        u[k] = phi * u[k - 1] + np.sqrt(max(1.0 - phi * phi, 0.0)) * rng.normal(0.0, 1.0)

    def interp_u(t_val: float) -> float:
        return float(np.interp(t_val, unique_times, u))

    t_mid = t_start + 0.5 * baseline_days
    resolved_rows: list[dict] = []
    blended_rows: list[dict] = []

    for mjd, band in obs_records:
        amp = 150.0 * band_amp_map.get(band, 1.0)
        base_a = band_base_flux.get(band, 1000.0)
        base_b = base_a * flux_ratio
        t_norm = (mjd - t_mid) / (0.5 * baseline_days)

        true_a = base_a + amp * interp_u(mjd)
        true_b = base_b + amp * flux_ratio * interp_u(mjd - true_delay_days) + microlensing_slope * amp * t_norm

        err_a = noise_fraction * amp
        err_b = noise_fraction * amp * max(flux_ratio, 0.4)
        obs_a = true_a + rng.normal(0.0, err_a)
        obs_b = true_b + rng.normal(0.0, err_b)

        resolved_rows.append(
            {"mjd": mjd, "band": band, "component": "A", "flux": obs_a, "flux_err": err_a}
        )
        resolved_rows.append(
            {"mjd": mjd, "band": band, "component": "B", "flux": obs_b, "flux_err": err_b}
        )

        # Blended light curve without microlensing slope for clean delayed-mixture test
        true_blend = base_a + base_b + amp * (interp_u(mjd) + flux_ratio * interp_u(mjd - true_delay_days))
        err_blend = noise_fraction * amp
        blended_rows.append(
            {
                "mjd": mjd,
                "band": band,
                "flux": true_blend + rng.normal(0.0, err_blend),
                "flux_err": err_blend,
            }
        )

    return pd.DataFrame(resolved_rows), pd.DataFrame(blended_rows)


class MultiImageMicrolensedDRWKernel(kernels.Kernel):
    """Simultaneous N-image (A, B, C, D, ...) multi-band DRW + per-image Matérn-5/2 microlensing GP kernel.

    Enforces exact multi-image delay closure `Delta t_{XY} = Delta t_{AY} - Delta t_{AX}` via `t_eff = t - delays[c]`
    while allowing each non-reference image `c >= 1` its own differential Matérn-5/2 caustic variance `sigma_micro[c]^2`
    with shared stellar crossing timescale `tau_micro`. Setting `coupled=False` yields the exact N-image uncoupled null H0.
    """

    tau: jax.Array
    band_amps: jax.Array
    comp_ratios: jax.Array
    comp_delays: jax.Array
    comp_sigma_micro: jax.Array
    tau_micro: jax.Array
    coupled: bool

    def __init__(
        self,
        tau: jax.Array,
        band_amps: jax.Array,
        comp_ratios: jax.Array,
        comp_delays: jax.Array,
        comp_sigma_micro: jax.Array,
        tau_micro: jax.Array,
        *,
        coupled: bool = True,
    ) -> None:
        self.tau = tau
        self.band_amps = band_amps
        self.comp_ratios = comp_ratios
        self.comp_delays = comp_delays
        self.comp_sigma_micro = comp_sigma_micro
        self.tau_micro = tau_micro
        self.coupled = coupled

    def evaluate(
        self,
        X1: tuple[jax.Array, jax.Array, jax.Array],
        X2: tuple[jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        t1, c1, b1 = X1
        t2, c2, b2 = X2
        a1 = self.band_amps[b1]
        a2 = self.band_amps[b2]
        s1 = a1 * self.comp_ratios[c1]
        s2 = a2 * self.comp_ratios[c2]

        if self.coupled:
            t1_eff = t1 - self.comp_delays[c1]
            t2_eff = t2 - self.comp_delays[c2]
            k_int = s1 * s2 * jnp.exp(-jnp.abs(t1_eff - t2_eff) / self.tau)
        else:
            same_comp = jnp.where(c1 == c2, 1.0, 0.0)
            k_int = same_comp * s1 * s2 * jnp.exp(-jnp.abs(t1 - t2) / self.tau)

        same_non_ref = jnp.where((c1 == c2) & (c1 >= 1), 1.0, 0.0)
        sig_m = self.comp_sigma_micro[c1]
        r_mat = jnp.sqrt(5.0) * jnp.abs(t1 - t2) / self.tau_micro
        k_micro = (
            same_non_ref
            * (sig_m**2)
            * a1
            * a2
            * (1.0 + r_mat + (r_mat**2) / 3.0)
            * jnp.exp(-r_mat)
        )
        return k_int + k_micro


@dataclass(frozen=True)
class MultiImageQuadFitResult:
    """Simultaneous N-image (3- or 4-image quad/triple) coupled DRW + microlensing GP fit."""

    best_model: str
    image_labels: tuple[str, ...]
    delays_vs_a_days: dict[str, float]
    delay_errs_vs_a_days: dict[str, float]
    flux_ratios_vs_a: dict[str, float]
    sigma_micro_by_image: dict[str, float]
    tau_days: float
    tau_micro_days: float
    band_amplitudes: dict[str, float]
    log_likelihood_lensed: float
    log_likelihood_null: float
    delta_log_likelihood: float
    delta_bic: float
    static_delta_bic: float
    micro_delta_bic: float
    n_epochs_by_image: dict[str, int]
    delay_grid: np.ndarray
    conditional_profile_ll: dict[str, np.ndarray]
    is_interior_optimum: bool
    delay_cov_days2: np.ndarray | None = None


def _build_multi_image_design_matrix(
    t_norm: np.ndarray,
    comp_idx: np.ndarray,
    band_idx: np.ndarray,
    n_comps: int,
    n_bands: int,
    *,
    microlensing_poly_order: int = 1,
) -> np.ndarray:
    """Construct GLS design matrix: per-(component, band) offsets + optional polynomial drift on c >= 1."""
    cols: list[np.ndarray] = []
    for c in range(n_comps):
        for b in range(n_bands):
            mask_cb = (comp_idx == c) & (band_idx == b)
            if np.any(mask_cb):
                cols.append(mask_cb.astype(np.float64))
                if c >= 1:
                    for p in range(1, microlensing_poly_order + 1):
                        cols.append(np.where(mask_cb, t_norm**p, 0.0))
    if not cols:
        return np.ones((len(t_norm), 1), dtype=np.float64)
    return np.column_stack(cols)


def _compute_multi_image_band_scales(
    y_raw: np.ndarray,
    y_err_raw: np.ndarray,
    comp_idx_np: np.ndarray,
    band_idx_np: np.ndarray,
    n_comps: int,
    n_bands: int,
) -> np.ndarray:
    """Compute shared per-band normalization across all N lensed images."""
    scales = np.ones(n_bands, dtype=np.float64)
    for b in range(n_bands):
        b_mask = band_idx_np == b
        if not np.any(b_mask):
            continue
        resids: list[np.ndarray] = []
        for c in range(n_comps):
            cb_mask = b_mask & (comp_idx_np == c)
            if np.any(cb_mask):
                vals = y_raw[cb_mask]
                resids.append(vals - float(np.median(vals)))
        r_all = np.concatenate(resids) if resids else y_raw[b_mask]
        disp = float(np.std(r_all)) if len(r_all) >= 2 else 0.0
        err_med = float(np.median(y_err_raw[b_mask]))
        scales[b] = max(disp, err_med, 1e-6)
    return scales


def _top_interior_peaks(grid: np.ndarray, prof: np.ndarray, k: int = 3, min_sep_days: float = 25.0) -> list[float]:
    """Select up to k well-separated interior local maxima of a 1D profile log-likelihood."""
    if len(prof) < 3:
        return [float(grid[int(np.argmax(prof))])]
    interior_mask = (prof[1:-1] >= prof[:-2]) & (prof[1:-1] >= prof[2:])
    cand_indices = (np.where(interior_mask)[0] + 1).tolist()
    if not cand_indices:
        cand_indices = [int(np.argmax(prof))]
    cand_indices.sort(key=lambda idx: float(prof[idx]), reverse=True)
    chosen: list[float] = []
    for idx in cand_indices:
        val = float(grid[idx])
        if all(abs(val - prev) >= min_sep_days for prev in chosen):
            chosen.append(val)
            if len(chosen) >= k:
                break
    return chosen


def fit_multi_image_quad_drw(
    lc_df: pd.DataFrame,
    *,
    delay_min_days: float = -450.0,
    delay_max_days: float = 450.0,
    delay_grid_steps: int = 301,
    tau_min_days: float = 15.0,
    tau_max_days: float = 2500.0,
    tau_micro_min_days: float = 220.0,
    tau_micro_max_days: float = 3000.0,
    initial_flux_ratios: dict[str, float] | None = None,
    min_epochs_per_image: int = 6,
    use_mag_space: bool = True,
) -> MultiImageQuadFitResult:
    """Simultaneously fit 3- or 4-image (A, B, C, [D]) lensed light curves with DRW + Matérn-5/2 microlensing.

    Algorithm:
    1. Fits both M1_STATIC_QUAD (coupled DRW + per-image linear drift, sigma_micro=0) and
       M2_MICROLENSED_QUAD (coupled DRW + per-image Matérn-5/2 microlensing GP) against their
       exact N-image uncoupled null hypotheses H0.
    2. Escapes the O(G^{N-1}) multi-delay grid curse via sequential marginal conditioning:
       scans Delta t_{AB} on (A, B), then scans Delta t_{AC} on (A, B, C) borrowing the joint A+B
       intrinsic signal, then scans Delta t_{AD} on (A, B, C, D) borrowing A+B+C, followed by
       simultaneous full-parameter L-BFGS-B polishing over all (N-1) delays + hyperparameters.
    3. Selects M2_MICROLENSED_QUAD vs M1_STATIC_QUAD via exact Schwarz BIC.
    """
    required = {"mjd", "flux", "flux_err", "band", "component"}
    missing = required - set(lc_df.columns)
    if missing:
        raise ValueError(f"lc_df missing required columns: {sorted(missing)}")

    df = lc_df.dropna(subset=["mjd", "flux", "flux_err", "band", "component"]).copy()
    if use_mag_space:
        df = df[df["flux"] > 0.0].copy()
    df["component"] = df["component"].astype(str).str.strip()
    counts = df["component"].value_counts()
    valid_labels = sorted([lbl for lbl, cnt in counts.items() if int(cnt) >= min_epochs_per_image])
    if "A" not in valid_labels or len(valid_labels) < 2:
        raise ValueError(f"Need image 'A' plus >=1 counter-image with >={min_epochs_per_image} epochs; got {counts.to_dict()}.")

    df = df[df["component"].isin(valid_labels)].sort_values("mjd").reset_index(drop=True)
    comp_to_idx = {lbl: i for i, lbl in enumerate(valid_labels)}
    n_comps = len(valid_labels)
    n_delays = n_comps - 1

    bands = sorted(df["band"].astype(str).unique().tolist())
    band_to_idx = {b: i for i, b in enumerate(bands)}
    n_bands = len(bands)

    t_raw = df["mjd"].to_numpy(dtype=np.float64)
    t0 = float(np.median(t_raw))
    t_centered = t_raw - t0
    t_norm = t_centered / max(float(np.ptp(t_centered)) / 2.0, 1.0)

    comp_np = df["component"].map(comp_to_idx).to_numpy(dtype=np.int32)
    band_np = df["band"].astype(str).map(band_to_idx).to_numpy(dtype=np.int32)

    f_raw = df["flux"].to_numpy(dtype=np.float64)
    f_err_raw = df["flux_err"].to_numpy(dtype=np.float64)
    if use_mag_space:
        y_raw, y_err_raw = _flux_to_mag_space(f_raw, f_err_raw)
    else:
        y_raw, y_err_raw = f_raw, f_err_raw
    band_scales = _compute_multi_image_band_scales(y_raw, y_err_raw, comp_np, band_np, n_comps, n_bands)
    row_scales = band_scales[band_np]
    y_norm_np = y_raw / row_scales
    yerr2_norm_np = (y_err_raw / row_scales) ** 2

    init_ratios: list[float] = []
    for lbl in valid_labels[1:]:
        if use_mag_space:
            init_ratios.append(1.0)
        elif initial_flux_ratios and lbl in initial_flux_ratios and np.isfinite(initial_flux_ratios[lbl]):
            init_ratios.append(float(np.clip(initial_flux_ratios[lbl], 0.08, 4.0)))
        else:
            fa = df.loc[df["component"] == "A", "flux"].median()
            fx = df.loc[df["component"] == lbl, "flux"].median()
            est = float(fx / fa) if (np.isfinite(fa) and fa > 0 and np.isfinite(fx) and fx > 0) else 0.7
            init_ratios.append(float(np.clip(est, 0.08, 4.0)))

    delay_grid = np.linspace(delay_min_days, delay_max_days, delay_grid_steps, dtype=np.float64)

    def _fit_family(use_microlensing: bool) -> dict[str, object]:
        # Keep M1_STATIC_QUAD strictly nested inside M2_MICROLENSED_QUAD (at sigma_micro -> 0)
        poly_ord = 1
        design_full_np = _build_multi_image_design_matrix(
            t_norm, comp_np, band_np, n_comps, n_bands, microlensing_poly_order=poly_ord
        )

        # Parameter layout u:
        # [log_tau, log_jitter, log_band_amps(n_bands), log_ratios(n_delays), (if micro: log_sig_micro(n_delays), log_tau_micro)]
        p0_list = [np.log(180.0), np.log(0.02)] + [0.0] * n_bands + [float(np.log(r)) for r in init_ratios]
        bounds_list = (
            [(np.log(tau_min_days), np.log(tau_max_days)), (np.log(1e-4), np.log(1.5))]
            + [(np.log(0.05), np.log(20.0))] * n_bands
            + [(np.log(0.04), np.log(6.0))] * n_delays
        )
        if use_microlensing:
            p0_list += [np.log(0.18)] * n_delays + [np.log(550.0)]
            bounds_list += [(np.log(1e-3), np.log(2.5))] * n_delays + [
                (np.log(tau_micro_min_days), np.log(tau_micro_max_days))
            ]

        p0 = np.array(p0_list, dtype=np.float64)
        X_full = (jnp.asarray(t_centered), jnp.asarray(comp_np), jnp.asarray(band_np))
        y_full = jnp.asarray(y_norm_np)
        yerr2_full = jnp.asarray(yerr2_norm_np)
        design_full = jnp.asarray(design_full_np)

        def _unpack(u: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            tau = jnp.exp(u[0])
            jitter = jnp.exp(u[1])
            b_amps = jnp.exp(u[2 : 2 + n_bands])
            idx_r = 2 + n_bands
            ratios = jnp.concatenate([jnp.ones(1), jnp.exp(u[idx_r : idx_r + n_delays])])
            if use_microlensing:
                idx_m = idx_r + n_delays
                sig_m = jnp.concatenate([jnp.zeros(1), jnp.exp(u[idx_m : idx_m + n_delays])])
                tau_m = jnp.exp(u[idx_m + n_delays])
            else:
                sig_m = jnp.zeros(n_comps)
                tau_m = jnp.asarray(500.0)
            return tau, jitter, b_amps, ratios, sig_m, tau_m

        @jax.jit
        def ll_null_fn(u: jax.Array) -> jax.Array:
            tau, jitter, b_amps, ratios, sig_m, tau_m = _unpack(u)
            kern = MultiImageMicrolensedDRWKernel(
                tau=tau,
                band_amps=b_amps,
                comp_ratios=ratios,
                comp_delays=jnp.zeros(n_comps),
                comp_sigma_micro=sig_m,
                tau_micro=tau_m,
                coupled=False,
            )
            gp = GaussianProcess(kern, X_full, diag=yerr2_full + jitter**2)
            return _gls_profiled_log_likelihood(gp, y_full, design_full)

        @jax.jit
        def ll_coupled_fn(u: jax.Array, delays_non_a: jax.Array) -> jax.Array:
            tau, jitter, b_amps, ratios, sig_m, tau_m = _unpack(u)
            full_delays = jnp.concatenate([jnp.zeros(1), delays_non_a])
            kern = MultiImageMicrolensedDRWKernel(
                tau=tau,
                band_amps=b_amps,
                comp_ratios=ratios,
                comp_delays=full_delays,
                comp_sigma_micro=sig_m,
                tau_micro=tau_m,
                coupled=True,
            )
            gp = GaussianProcess(kern, X_full, diag=yerr2_full + jitter**2)
            return _gls_profiled_log_likelihood(gp, y_full, design_full)

        vg_null = jax.jit(jax.value_and_grad(lambda u: -ll_null_fn(u)))

        def _obj_null(u: np.ndarray) -> tuple[float, np.ndarray]:
            val, grad = vg_null(jnp.asarray(u))
            return float(val), np.asarray(grad, dtype=np.float64)

        res_null = optimize.minimize(
            _obj_null,
            p0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_list,
        )
        ll_null_val = -float(res_null.fun)
        u_null = res_null.x.copy()

        def _build_prefix_vmap_scanner(
            n_sub_comps: int,
            x_sub: tuple[jax.Array, jax.Array, jax.Array],
            y_sub_arr: jax.Array,
            yerr2_sub_arr: jax.Array,
            des_sub_arr: jax.Array,
        ):
            def _scan_one_delay(u_vec: jax.Array, prev_d: jax.Array, d_trial: jax.Array) -> jax.Array:
                tau, jitter, b_amps, ratios, sig_m, tau_m = _unpack(u_vec)
                d_prefix = jnp.concatenate([jnp.zeros(1), prev_d, jnp.asarray([d_trial])])
                kern = MultiImageMicrolensedDRWKernel(
                    tau=tau,
                    band_amps=b_amps,
                    comp_ratios=ratios[:n_sub_comps],
                    comp_delays=d_prefix,
                    comp_sigma_micro=sig_m[:n_sub_comps],
                    tau_micro=tau_m,
                    coupled=True,
                )
                gp = GaussianProcess(kern, x_sub, diag=yerr2_sub_arr + jitter**2)
                return _gls_profiled_log_likelihood(gp, y_sub_arr, des_sub_arr)

            return jax.jit(jax.vmap(_scan_one_delay, in_axes=(None, None, 0)))

        # Sequential marginal conditioning on prefix subsets {A, B}, {A, B, C}, {A, B, C, D}
        seed_vectors: list[list[float]] = [[]]
        u_fast = u_null.copy()
        u_fast[0] = np.log(max(tau_min_days * 2.0, 45.0))
        u_null_jnp = jnp.asarray(u_null)
        u_fast_jnp = jnp.asarray(u_fast)
        grid_jnp = jnp.asarray(delay_grid)

        for k_step in range(1, n_comps):
            sub_mask = comp_np <= k_step
            t_sub = jnp.asarray(t_centered[sub_mask])
            c_sub = jnp.asarray(comp_np[sub_mask])
            b_sub = jnp.asarray(band_np[sub_mask])
            y_sub = jnp.asarray(y_norm_np[sub_mask])
            yerr2_sub = jnp.asarray(yerr2_norm_np[sub_mask])
            des_sub = jnp.asarray(
                _build_multi_image_design_matrix(
                    t_norm[sub_mask], comp_np[sub_mask], band_np[sub_mask], k_step + 1, n_bands, microlensing_poly_order=poly_ord
                )
            )
            vmap_scan = _build_prefix_vmap_scanner(k_step + 1, (t_sub, c_sub, b_sub), y_sub, yerr2_sub, des_sub)
            next_seeds: list[tuple[float, list[float]]] = []

            for prev_vec in seed_vectors[:2]:
                prev_jnp = jnp.asarray(prev_vec, dtype=jnp.float64)
                prof_n = np.asarray(vmap_scan(u_null_jnp, prev_jnp, grid_jnp), dtype=np.float64)
                prof_f = np.asarray(vmap_scan(u_fast_jnp, prev_jnp, grid_jnp), dtype=np.float64)
                env = np.maximum(prof_n, prof_f)
                peaks = _top_interior_peaks(delay_grid, env, k=3 if k_step == 1 else 2)
                for pk in peaks:
                    idx_pk = int(np.argmin(np.abs(delay_grid - pk)))
                    next_seeds.append((float(env[idx_pk]), [*prev_vec, pk]))

            next_seeds.sort(key=lambda item: item[0], reverse=True)
            seed_vectors = [vec for _, vec in next_seeds[:4]]

        # Simultaneous full-parameter L-BFGS-B polish across all N images
        vg_coupled = jax.jit(
            jax.value_and_grad(lambda theta: -ll_coupled_fn(theta[:-n_delays], theta[-n_delays:]))
        )

        def _obj_coupled(theta: np.ndarray) -> tuple[float, np.ndarray]:
            val, grad = vg_coupled(jnp.asarray(theta))
            return float(val), np.asarray(grad, dtype=np.float64)

        full_bounds = bounds_list + [(delay_min_days, delay_max_days)] * n_delays
        best_ll = -float("inf")
        best_theta = np.concatenate([u_null, np.array(seed_vectors[0], dtype=np.float64)])
        best_interior_ll = -float("inf")
        best_interior_theta: np.ndarray | None = None

        for d_seed in seed_vectors[:4]:
            for tau_try in (None, 55.0):
                u_start = u_null.copy()
                if tau_try is not None:
                    u_start[0] = np.log(tau_try)
                theta0 = np.concatenate([u_start, np.array(d_seed, dtype=np.float64)])
                res_c = optimize.minimize(_obj_coupled, theta0, method="L-BFGS-B", jac=True, bounds=full_bounds)
                ll_c = -float(res_c.fun)
                d_fit = res_c.x[-n_delays:]
                hit_wall = bool(
                    np.any(np.abs(d_fit - delay_min_days) <= 1.5)
                    or np.any(np.abs(d_fit - delay_max_days) <= 1.5)
                )
                if ll_c > best_ll:
                    best_ll = ll_c
                    best_theta = res_c.x.copy()
                if (not hit_wall) and ll_c > best_interior_ll:
                    best_interior_ll = ll_c
                    best_interior_theta = res_c.x.copy()

        # Prefer strict interior optimum unless boundary exceeds it by >6 logL units
        if best_interior_theta is not None and (best_ll - best_interior_ll) < 6.0:
            best_theta = best_interior_theta
            best_ll = best_interior_ll

        u_best = best_theta[:-n_delays]
        d_best = best_theta[-n_delays:]

        # Conditional 1D profile logL for each image X + joint Hessian marginal covariance
        cond_profiles: dict[str, np.ndarray] = {}
        cond_errs_arr = np.zeros(n_delays, dtype=np.float64)
        for j_idx, lbl in enumerate(valid_labels[1:]):
            def _eval_slice(dt_val: jax.Array, j_fixed: int = j_idx) -> jax.Array:
                d_mod = jnp.asarray(d_best).at[j_fixed].set(dt_val)
                return ll_coupled_fn(jnp.asarray(u_best), d_mod)

            prof_j = np.asarray(jax.jit(jax.vmap(_eval_slice))(jnp.asarray(delay_grid)), dtype=np.float64)
            cond_profiles[f"A{lbl}"] = prof_j - ll_null_val
            cond_errs_arr[j_idx] = _estimate_curvature_uncertainty(delay_grid, prof_j, float(d_best[j_idx]))

        delay_cov_mat, marginal_errs = _estimate_joint_delay_covariance(
            vg_coupled, best_theta, n_delays, cond_errs_arr
        )
        d_errs: dict[str, float] = {
            f"A{lbl}": float(marginal_errs[j_idx]) for j_idx, lbl in enumerate(valid_labels[1:])
        }

        delta_ll = best_ll - ll_null_val
        # Coupled H1 adds exactly (N_img - 1) delay parameters relative to uncoupled H0!
        delta_bic = 2.0 * delta_ll - float(n_delays) * np.log(len(df))

        tau_val, _, b_amps_val, ratios_val, sig_m_val, tau_m_val = _unpack(jnp.asarray(u_best))
        hit_any_delay = bool(
            np.any(np.abs(d_best - delay_min_days) <= 1.5) or np.any(np.abs(d_best - delay_max_days) <= 1.5)
        )
        hit_tau = bool(float(tau_val) <= tau_min_days * 1.02 or float(tau_val) >= tau_max_days * 0.98)

        return {
            "u_best": u_best,
            "d_best": d_best,
            "d_errs": d_errs,
            "delay_cov": delay_cov_mat,
            "cond_profiles": cond_profiles,
            "ll_lensed": best_ll,
            "ll_null": ll_null_val,
            "delta_ll": delta_ll,
            "delta_bic": float(delta_bic),
            "tau_days": float(tau_val),
            "tau_micro_days": float(tau_m_val) if use_microlensing else float("nan"),
            "ratios": np.asarray(ratios_val, dtype=np.float64),
            "sig_micro": np.asarray(sig_m_val, dtype=np.float64),
            "band_amps": {
                b: float(np.asarray(b_amps_val, dtype=np.float64)[i] * band_scales[i])
                for i, b in enumerate(bands)
            },
            "is_interior": not (hit_any_delay or hit_tau),
        }

    m1 = _fit_family(use_microlensing=False)
    m2 = _fit_family(use_microlensing=True)

    # Exact nested Schwarz complexity difference: M2 adds n_delays sigma_micro + 1 tau_micro over M1
    delta_k_m2_vs_m1 = n_delays + 1
    bic_m2_vs_m1 = 2.0 * (float(m2["ll_lensed"]) - float(m1["ll_lensed"])) - float(delta_k_m2_vs_m1) * np.log(len(df))
    choose_m2 = bool(bic_m2_vs_m1 > 0.0)
    chosen = m2 if choose_m2 else m1

    d_arr = np.asarray(chosen["d_best"], dtype=np.float64)
    r_arr = np.asarray(chosen["ratios"], dtype=np.float64)
    s_arr = np.asarray(chosen["sig_micro"], dtype=np.float64)

    return MultiImageQuadFitResult(
        best_model="M2_MICROLENSED_QUAD" if choose_m2 else "M1_STATIC_QUAD",
        image_labels=tuple(valid_labels),
        delays_vs_a_days={f"A{lbl}": float(d_arr[i]) for i, lbl in enumerate(valid_labels[1:])},
        delay_errs_vs_a_days=dict(chosen["d_errs"]),
        flux_ratios_vs_a={lbl: float(r_arr[i + 1]) for i, lbl in enumerate(valid_labels[1:])},
        sigma_micro_by_image={lbl: float(s_arr[i + 1]) for i, lbl in enumerate(valid_labels[1:])},
        tau_days=float(chosen["tau_days"]),
        tau_micro_days=float(chosen["tau_micro_days"]),
        band_amplitudes=dict(chosen["band_amps"]),
        log_likelihood_lensed=float(chosen["ll_lensed"]),
        log_likelihood_null=float(chosen["ll_null"]),
        delta_log_likelihood=float(chosen["delta_ll"]),
        delta_bic=float(chosen["delta_bic"]),
        static_delta_bic=float(m1["delta_bic"]),
        micro_delta_bic=float(m2["delta_bic"]),
        n_epochs_by_image={lbl: int((df["component"] == lbl).sum()) for lbl in valid_labels},
        delay_grid=delay_grid,
        conditional_profile_ll=dict(chosen["cond_profiles"]),
        is_interior_optimum=bool(chosen["is_interior"]),
        delay_cov_days2=np.asarray(chosen["delay_cov"], dtype=np.float64),
    )


def simulate_quad_lensed_lightcurve(
    *,
    true_delays_vs_a: dict[str, float] | None = None,
    flux_ratios_vs_a: dict[str, float] | None = None,
    sigma_micro_by_image: dict[str, float] | None = None,
    tau_days: float = 140.0,
    tau_micro_days: float = 480.0,
    n_epochs: int = 55,
    baseline_days: float = 1600.0,
    noise_fraction: float = 0.06,
    seed: int = 123,
) -> pd.DataFrame:
    """Simulate a 4-image (A, B, C, D) quad light curve with intrinsic DRW + Matérn-5/2 microlensing."""
    delays = true_delays_vs_a or {"AB": 12.0, "AC": 38.0, "AD": 68.0}
    ratios = flux_ratios_vs_a or {"B": 0.92, "C": 0.78, "D": 0.42}
    micros = sigma_micro_by_image or {"B": 0.35, "C": 0.10, "D": 0.20}

    rng = np.random.default_rng(seed)
    t_start = 56900.0
    mjds = np.sort(rng.uniform(t_start, t_start + baseline_days, size=n_epochs))

    labels = ["A"] + [k[1:] for k in delays]
    shift_map = {"A": 0.0, **{k[1:]: float(v) for k, v in delays.items()}}
    all_eff = np.unique(np.concatenate([mjds - shift_map[lbl] for lbl in labels]))
    all_eff.sort()

    u = np.empty(len(all_eff), dtype=np.float64)
    u[0] = rng.normal(0.0, 1.0)
    for idx in range(1, len(all_eff)):
        dt = all_eff[idx] - all_eff[idx - 1]
        phi = np.exp(-dt / tau_days)
        u[idx] = phi * u[idx - 1] + np.sqrt(max(1.0 - phi * phi, 0.0)) * rng.normal(0.0, 1.0)

    # Exact Matérn-5/2 Cholesky draw on mjds for differential microlensing per non-A image
    dt_mat = np.abs(mjds[:, None] - mjds[None, :])
    r_m = np.sqrt(5.0) * dt_mat / tau_micro_days
    k_mat52 = (1.0 + r_m + (r_m**2) / 3.0) * np.exp(-r_m) + 1e-8 * np.eye(len(mjds))
    chol_m = np.linalg.cholesky(k_mat52)

    rows: list[dict[str, object]] = []
    amp_a = 180.0
    base_a = 1500.0
    for lbl in labels:
        r_lbl = 1.0 if lbl == "A" else float(ratios.get(lbl, 0.6))
        sig_m = 0.0 if lbl == "A" else float(micros.get(lbl, 0.0))
        micro_draw = sig_m * amp_a * (chol_m @ rng.normal(size=len(mjds)))
        u_shifted = np.interp(mjds - shift_map[lbl], all_eff, u)
        err = noise_fraction * amp_a * max(r_lbl, 0.35)
        flux = base_a * r_lbl + amp_a * r_lbl * u_shifted + micro_draw + rng.normal(0.0, err, size=len(mjds))
        for m_val, f_val in zip(mjds, flux, strict=True):
            rows.append(
                {
                    "mjd": float(m_val),
                    "band": "Gaia_G",
                    "component": lbl,
                    "flux": float(f_val),
                    "flux_err": float(err),
                }
            )
    return pd.DataFrame(rows)
