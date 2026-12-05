"""Local JAX + tinygp multi-band Damped Random Walk (DRW) time-delay inference engine.

Supports two physical regimes for Gaia DR4 GravLens + Rubin ugrizy light curves:
1. Resolved two-component mode (theta >= ~1.2"): joint multi-band cross-component DRW GP
   with shared cosmological delay delta_t and linear microlensing drift nuisance terms.
2. Unresolved/blended echo mode (theta < ~1.2"): exact delayed-mixture DRW GP informed by
   Gaia DR4's space-measured flux ratio f_B / f_A (extending QUELLS arXiv:2611.38153v1).
"""

from __future__ import annotations

from dataclasses import dataclass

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


def _gls_profiled_log_likelihood(gp: GaussianProcess, y: jax.Array, design: jax.Array) -> jax.Array:
    """Evaluate exact GP log-likelihood with linear mean parameters profiled out via GLS."""
    # tinygp's solver.solve_triangular solves L^{-1} X where K = L L^T
    k_inv_phi = gp.solver.solve_triangular(design)
    k_inv_y = gp.solver.solve_triangular(y[:, None])[:, 0]

    # Normal equations in whitened space: (Phi^T K^-1 Phi) beta = Phi^T K^-1 y
    gram = k_inv_phi.T @ k_inv_phi + 1e-10 * jnp.eye(design.shape[1])
    rhs = k_inv_phi.T @ k_inv_y
    beta_hat = jnp.linalg.solve(gram, rhs)

    resid = y - design @ beta_hat
    return gp.log_probability(resid)


def _estimate_curvature_uncertainty(
    delay_grid: np.ndarray,
    profile_ll: np.ndarray,
    best_delay: float,
) -> float:
    """Estimate 1-sigma delay uncertainty from local curvature (or FWHM fallback) of profile logL."""
    idx = int(np.argmin(np.abs(delay_grid - best_delay)))
    if 0 < idx < len(delay_grid) - 1:
        dt = float(delay_grid[idx + 1] - delay_grid[idx])
        second_deriv = (profile_ll[idx + 1] - 2.0 * profile_ll[idx] + profile_ll[idx - 1]) / (dt**2)
        if second_deriv < -1e-6:
            return float(np.sqrt(-1.0 / second_deriv))
    # Fallback: half-width where logL drops by 0.5
    above = delay_grid[profile_ll >= float(np.max(profile_ll)) - 0.5]
    if len(above) >= 2:
        return float(max(0.5 * (above[-1] - above[0]), 0.5))
    return float("nan")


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
) -> TimeDelayFitResult:
    """Fit a joint multi-band DRW time-delay model to resolved A & B component light curves.

    Required columns in `lc_df`: `mjd`, `flux`, `flux_err`, `band`, `component` ('A' or 'B').
    """
    required = {"mjd", "flux", "flux_err", "band", "component"}
    missing = required - set(lc_df.columns)
    if missing:
        raise ValueError(f"lc_df missing required columns: {sorted(missing)}")

    df = lc_df.dropna(subset=["mjd", "flux", "flux_err", "band", "component"]).copy()
    df = df[df["component"].isin(["A", "B"])].sort_values("mjd").reset_index(drop=True)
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

    y_raw = df["flux"].to_numpy(dtype=np.float64)
    y_err_raw = df["flux_err"].to_numpy(dtype=np.float64)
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

    # Re-evaluate clean profile curve at the best-fit DRW hyperparameters
    scan_best = jax.jit(jax.vmap(lambda d: log_like_coupled(jnp.asarray(best_params), d)))
    profile_ll_best = np.asarray(scan_best(jnp.asarray(delay_grid)), dtype=np.float64)
    delay_err = _estimate_curvature_uncertainty(delay_grid, profile_ll_best, best_delay)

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
    microlensing_poly_order: int = 0,
    initial_flux_ratio: float | None = None,
) -> TimeDelayFitResult:
    """Fit a joint multi-band DRW + smooth Matérn-3/2 stochastic microlensing GP across surveys.

    Designed for long multi-survey baselines (e.g. 12-year Gaia DR4 G + Vera C. Rubin ugrizy)
    where slow stellar microlensing caustics modulate Component B while fast intrinsic AGN
    variations correlate across A and B at cosmological lag `delay_days`.
    """
    required = {"mjd", "flux", "flux_err", "band", "component"}
    missing = required - set(lc_df.columns)
    if missing:
        raise ValueError(f"lc_df missing required columns: {sorted(missing)}")

    df = lc_df.dropna(subset=["mjd", "flux", "flux_err", "band", "component"]).copy()
    df = df[df["component"].isin(["A", "B"])].sort_values("mjd").reset_index(drop=True)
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

    y_raw = df["flux"].to_numpy(dtype=np.float64)
    y_err_raw = df["flux_err"].to_numpy(dtype=np.float64)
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
    delay_err = _estimate_curvature_uncertainty(delay_grid, profile_ll_best, best_delay)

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
    """Compute exact GP posterior conditional expectation of the smooth Matérn-3/2 microlensing curve on B.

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
