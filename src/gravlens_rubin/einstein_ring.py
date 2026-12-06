"""Pixel-level HST Einstein-ring (EPL + External Shear + lensed host galaxy) modeling engine.

Extends point-source Gaia astrometry by forward-ray-tracing a PSF-convolved elliptical Sersic/exponential
quasar host galaxy through the exact Tessore & Metcalf (2015) EPL + external shear deflection field
directly onto PSF- and deflector-subtracted HST cutouts. Breaking the 2-image quadrupole/shear degeneracy
directly measures (q_mass, PA_mass, gamma_ext, phi_ext) and shrinks the 2-image Fermat systematic floor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

from astropy.io import fits
from astropy.wcs import WCS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from gravlens_rubin.hst_astrometry import (
    gauss2d_ell,
    load_gaia_components_sorted,
    moffat2d,
    pick_best_hst_fits,
)
from gravlens_rubin.lens_mass import (
    EPLLensParameters,
    epl_shear_deflection_and_potential,
    evaluate_epl_fermat_potential,
    evaluate_epl_jacobian_and_parity,
)


@dataclass(frozen=True)
class EinsteinRingFitResult:
    """Joint Gaia-astrometry + pixel-level HST Einstein-ring EPL+Shear fit summary."""

    lens_source_id: int
    label: str
    instrument: str
    filter_name: str
    theta_e_arcsec: float
    q_mass: float
    pa_mass_deg_eon: float
    gamma_ext: float
    gamma_ext_pa_deg_eon: float
    gamma1: float
    gamma2: float
    lens_x_arcsec: float
    lens_y_arcsec: float
    source_x_arcsec: float
    source_y_arcsec: float
    host_re_arcsec: float
    host_q: float
    ring_snr: float
    ring_reduced_chi2: float
    delta_chi2_ring_vs_null: float
    delta_fermat_ab_arcsec2: float
    quadrupole_sys_frac_est: float
    parities: tuple[str, ...]
    astrom_rms_mas: float


def _build_moffat_psf_kernel(alpha_pix: float, beta: float, half_size: int = 10) -> np.ndarray:
    """Build a unit-sum 2D circular Moffat PSF convolution kernel."""
    grid = np.arange(-half_size, half_size + 1, dtype=np.float64)
    xx, yy = np.meshgrid(grid, grid)
    kern = moffat2d(xx, yy, 0.0, 0.0, 1.0, max(alpha_pix, 0.6), max(beta, 1.3))
    s = float(np.sum(kern))
    return kern / s if s > 0 else kern


def _sersic_host_profile(
    bx: np.ndarray,
    by: np.ndarray,
    bx0: float,
    by0: float,
    re_arcsec: float,
    q_h: float,
    pa_rad: float,
    n_sersic: float = 1.0,
) -> np.ndarray:
    """Evaluate a unit-peak elliptical Sersic host-galaxy profile in the source plane."""
    dx = bx - bx0
    dy = by - by0
    c, s = np.cos(pa_rad), np.sin(pa_rad)
    xp = dx * c + dy * s
    yp = -dx * s + dy * c
    q_eff = max(float(q_h), 0.30)
    r_ell = np.sqrt(q_eff * (xp**2) + (yp**2) / q_eff + 1e-10)
    b_n = 1.9992 * n_sersic - 0.3271
    re_eff = max(float(re_arcsec), 0.02)
    return np.exp(-b_n * ((r_ell / re_eff) ** (1.0 / n_sersic) - 1.0))


def fit_hst_einstein_ring(
    fits_path: Path,
    gaia_comps: pd.DataFrame,
    *,
    lens_source_id: int,
    label: str,
    gamma_slope: float = 2.0,
    plot_path: Path | None = None,
) -> EinsteinRingFitResult:
    """Jointly fit Gaia QSO astrometry + pixel-level HST Einstein-ring host emission with EPL+Shear."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(fits_path) as hdul:
            sci_hdu = None
            for h in hdul:
                if h.data is not None and h.data.ndim == 2:
                    sci_hdu = h
                    break
            if sci_hdu is None:
                raise ValueError(f"No 2D image in {fits_path}")
            img = np.asarray(sci_hdu.data, dtype=np.float64)
            hdr = sci_hdu.header
            phdr = hdul[0].header
            wcs = WCS(hdr)

    scales = [abs(s.to("arcsec").value) for s in wcs.proj_plane_pixel_scales()]
    pixscale = float(np.mean(scales))
    instr = str(phdr.get("INSTRUME") or hdr.get("INSTRUME") or "HST").strip()
    filt = str(phdr.get("FILTER") or phdr.get("FILTER1") or hdr.get("FILTER") or fits_path.name).strip()
    is_ir = "IR" in instr.upper() or "f160" in fits_path.name.lower()

    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    xc_img, yc_img = (nx - 1) / 2.0, (ny - 1) / 2.0
    r_center = np.hypot(xx - xc_img, yy - yc_img) * pixscale
    finite = np.isfinite(img)
    bg_mask = finite & (r_center > 2.0) & (r_center < 2.9)
    if int(np.sum(bg_mask)) < 30:
        bg_mask = finite & (r_center > 1.5)
    bg_med = float(np.median(img[bg_mask]))
    sky_noise = max(float(1.4826 * np.median(np.abs(img[bg_mask] - bg_med))), 1e-6)
    data = np.where(finite, img - bg_med, 0.0)

    n_comp = min(len(gaia_comps), 4)
    comps = gaia_comps.iloc[:n_comp].reset_index(drop=True)
    x_gaia, y_gaia = wcs.world_to_pixel_values(comps["ra"].to_numpy(float), comps["dec"].to_numpy(float))

    # Tangent-plane arcsec coordinates anchored on image A (matches lens_mass.py convention: +x = East, +y = North)
    ra0, dec0 = float(comps.iloc[0]["ra"]), float(comps.iloc[0]["dec"])
    cosd = float(np.cos(np.deg2rad(dec0)))
    x_obs_arc = (comps["ra"].to_numpy(float) - ra0) * cosd * 3600.0
    y_obs_arc = (comps["dec"].to_numpy(float) - dec0) * 3600.0

    # Stage 1: Gaia-anchored Moffat PSF fit
    fit_mask = finite & (r_center < 2.3)
    xm, ym, dm = xx[fit_mask], yy[fit_mask], data[fit_mask]
    sig_psf = np.sqrt(sky_noise**2 + np.maximum(dm, 0.0) * (0.04**2 * max(float(np.max(dm)), 1e-6) + sky_noise * 0.2))
    init_alpha = max(((0.14 if is_ir else 0.09) / pixscale) * 0.7, 1.0)
    init_amps = []
    for xg, yg in zip(x_gaia, y_gaia, strict=True):
        ix, iy = int(np.clip(round(float(xg)), 0, nx - 1)), int(np.clip(round(float(yg)), 0, ny - 1))
        patch = data[max(0, iy - 3) : min(ny, iy + 4), max(0, ix - 3) : min(nx, ix + 4)]
        init_amps.append(max(float(np.max(patch)), 5.0 * sky_noise))

    sol_psf = least_squares(
        lambda p: (
            dm
            - sum(
                moffat2d(xm, ym, float(x_gaia[k]) + p[0], float(y_gaia[k]) + p[1], p[4 + k], p[2], p[3])
                for k in range(n_comp)
            )
        )
        / sig_psf,
        [0.0, 0.0, init_alpha, 2.5] + init_amps,
        bounds=([-6.0, -6.0, 0.5, 1.2] + [0.0] * n_comp, [6.0, 6.0, 8.0, 8.0] + [np.inf] * n_comp),
        max_nfev=350,
    )
    dx_w, dy_w, alpha_f, beta_f = [float(v) for v in sol_psf.x[:4]]
    amps_f = sol_psf.x[4:]
    psf_img = np.zeros_like(data)
    for k in range(n_comp):
        psf_img += moffat2d(xx, yy, float(x_gaia[k]) + dx_w, float(y_gaia[k]) + dy_w, float(amps_f[k]), alpha_f, beta_f)
    resid_psf = data - psf_img

    # Stage 1B: Fit central elliptical deflector galaxy (excluding QSO cores)
    x_mid = float(np.mean(x_gaia) + dx_w)
    y_mid = float(np.mean(y_gaia) + dy_w)
    sep_max_pix = float(np.max(np.hypot(x_gaia - np.mean(x_gaia), y_gaia - np.mean(y_gaia))))
    search_rad = max(sep_max_pix * 0.85, 0.35 / pixscale)
    core_mask_pix = max((0.28 if is_ir else 0.18) / pixscale, 2.0)

    gal_mask = fit_mask.copy()
    for k in range(n_comp):
        gal_mask &= np.hypot(xx - (float(x_gaia[k]) + dx_w), yy - (float(y_gaia[k]) + dy_w)) > core_mask_pix
    inter_mask = (np.hypot(xx - x_mid, yy - y_mid) < search_rad) & gal_mask
    if np.any(inter_mask):
        yg0, xg0 = np.unravel_index(int(np.argmax(np.where(inter_mask, resid_psf, -1e9))), resid_psf.shape)
        amp_g0 = max(float(resid_psf[yg0, xg0]), 2.0 * sky_noise)
    else:
        xg0, yg0, amp_g0 = x_mid, y_mid, 2.0 * sky_noise

    xg_m, yg_m, rg_m = xx[gal_mask], yy[gal_mask], resid_psf[gal_mask]
    sig_g = np.sqrt(sky_noise**2 + np.maximum(rg_m, 0.0) * sky_noise * 0.25)
    sol_gal = least_squares(
        lambda p: (rg_m - gauss2d_ell(xg_m, yg_m, p[0], p[1], p[2], p[3], p[4], p[5])) / sig_g,
        [float(xg0), float(yg0), amp_g0, max(0.16 / pixscale, 1.5), 0.75, 0.0],
        bounds=(
            [x_mid - search_rad, y_mid - search_rad, 0.0, max(0.06 / pixscale, 1.0), 0.30, -np.pi],
            [x_mid + search_rad, y_mid + search_rad, np.inf, 0.65 / pixscale, 1.0, np.pi],
        ),
        max_nfev=400,
    )
    xg_f, yg_f, ampg_f, sigg_f, qg_f, pag_f = [float(v) for v in sol_gal.x]
    gal_img = gauss2d_ell(xx, yy, xg_f, yg_f, ampg_f, sigg_f, qg_f, pag_f)
    ring_data = resid_psf - gal_img

    # Map deflector centroid to Gaia tangent plane
    ra_gal, dec_gal = wcs.pixel_to_world_values(xg_f - dx_w, yg_f - dy_w)
    xd0 = float((float(ra_gal) - ra0) * cosd * 3600.0)
    yd0 = float((float(dec_gal) - dec0) * 3600.0)
    te_init = float(np.median(np.hypot(x_obs_arc - xd0, y_obs_arc - yd0)))

    # Convert every pixel center (shifted by -dx_w, -dy_w) to Gaia tangent-plane arcsec (+East, +North)
    ra_pix, dec_pix = wcs.pixel_to_world_values(xx - dx_w, yy - dy_w)
    pix_x_arc = (ra_pix - ra0) * cosd * 3600.0
    pix_y_arc = (dec_pix - dec0) * 3600.0

    # Einstein-ring fitting annulus: 0.62*theta_E <= r <= 1.55*theta_E, excluding QSO cores & deflector bulge
    r_from_lens = np.hypot(pix_x_arc - xd0, pix_y_arc - yd0)
    ring_mask = finite & (r_from_lens >= max(0.62 * te_init, 0.28)) & (r_from_lens <= min(1.55 * te_init, 2.0))
    qso_ring_excl = 0.28 if is_ir else 0.18
    for k in range(n_comp):
        ring_mask &= np.hypot(pix_x_arc - x_obs_arc[k], pix_y_arc - y_obs_arc[k]) > qso_ring_excl

    # Effective correlated drizzled-pixel area per PSF resolution element (prevents N_pix from overpowering Gaia astrometry)
    psf_corr_area = max(float(np.pi * (alpha_f**2)), 4.0)
    ring_weight_scale = float(np.sqrt(psf_corr_area))

    # Crop to tight bounding box around ring_mask for ultra-fast PSF convolution
    ys_idx, xs_idx = np.where(ring_mask)
    pad = 10
    y0_b, y1_b = max(0, int(ys_idx.min()) - pad), min(ny, int(ys_idx.max()) + pad + 1)
    x0_b, x1_b = max(0, int(xs_idx.min()) - pad), min(nx, int(xs_idx.max()) + pad + 1)

    px_box = pix_x_arc[y0_b:y1_b, x0_b:x1_b]
    py_box = pix_y_arc[y0_b:y1_b, x0_b:x1_b]
    rmask_box = ring_mask[y0_b:y1_b, x0_b:x1_b]
    rdata_box = ring_data[y0_b:y1_b, x0_b:x1_b]
    psf_box = psf_img[y0_b:y1_b, x0_b:x1_b]
    gal_box = gal_img[y0_b:y1_b, x0_b:x1_b]

    # Calibrated pixel noise in ring annulus: sky + shot + 3% PSF/deflector subtraction floor
    ring_sigma_box = np.sqrt(
        (1.5 * sky_noise) ** 2
        + (0.04 * np.abs(psf_box)) ** 2
        + (0.04 * np.abs(gal_box)) ** 2
    )
    psf_kern = _build_moffat_psf_kernel(alpha_f, beta_f, half_size=min(8, pad))

    # Dynamic 2-image parity assignment from (r_A, r_B)
    r0_d = float(np.hypot(x_obs_arc[0] - xd0, y_obs_arc[0] - yd0))
    r1_d = float(np.hypot(x_obs_arc[1] - xd0, y_obs_arc[1] - yd0))
    outer_idx = 0 if r0_d >= r1_d else 1
    inner_idx = 1 - outer_idx

    # Parameter vector: [theta_E, q_mass, phi_rad, g1, g2, xd, yd, host_re, host_q, host_pa]
    lb = np.array([0.55 * te_init, 0.45, -2.0 * np.pi, -0.18, -0.18, xd0 - 0.08, yd0 - 0.08, 0.04, 0.40, -np.pi])
    ub = np.array([1.55 * te_init, 0.99, 2.0 * np.pi, 0.18, 0.18, xd0 + 0.08, yd0 + 0.08, 0.45, 0.99, np.pi])

    y_ring_obs = rdata_box[rmask_box]
    sig_ring_obs = ring_sigma_box[rmask_box] * ring_weight_scale
    inv_var_ring = 1.0 / (sig_ring_obs**2)
    chi2_null_ring = float(np.sum((y_ring_obs / sig_ring_obs) ** 2))
    pos_sigma_lens = 0.030 if is_ir else 0.020

    def _eval_model(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        te, qm, phi_m, g1, g2, xd, yd, h_re, h_q, h_pa = u
        pa_deg = float(np.rad2deg(phi_m) % 180.0)

        # 1. Solve QSO source position beta_hat from Gaia image astrometry
        ax_q, ay_q, _ = epl_shear_deflection_and_potential(
            x_obs_arc, y_obs_arc, theta_e_arcsec=te, axis_ratio_q=qm, pa_deg_eon=pa_deg,
            gamma_slope=gamma_slope, gamma1=g1, gamma2=g2, lens_x_arcsec=xd, lens_y_arcsec=yd,
        )
        bx_q = x_obs_arc - ax_q
        by_q = y_obs_arc - ay_q
        tmp_p = EPLLensParameters(te, qm, pa_deg, gamma_slope, g1, g2, xd, yd, float(np.mean(bx_q)), float(np.mean(by_q)))
        jac, mus, _ = evaluate_epl_jacobian_and_parity(x_obs_arc, y_obs_arc, tmp_p)

        w_mats = np.zeros_like(jac)
        for i in range(n_comp):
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
        b_vec = np.stack([bx_q, by_q], axis=-1)
        beta_hat = np.linalg.solve(gram, np.einsum("nij,nik,nk->j", w_mats, w_mats, b_vec))
        dtheta = np.einsum("nij,nj->ni", w_mats, b_vec - beta_hat[None, :])
        pos_res = dtheta.reshape(-1) / 0.002  # 2 mas Gaia astrometric precision
        lens_res = np.array([(xd - xd0) / pos_sigma_lens, (yd - yd0) / pos_sigma_lens], dtype=np.float64)
        reg_res = np.array([(1.0 - qm) / 0.25, g1 / 0.08, g2 / 0.08], dtype=np.float64)

        parts = [pos_res, lens_res, reg_res]
        if n_comp == 2:
            det_o = jac[outer_idx, 0, 0] * jac[outer_idx, 1, 1] - jac[outer_idx, 0, 1] * jac[outer_idx, 1, 0]
            det_i = jac[inner_idx, 0, 0] * jac[inner_idx, 1, 1] - jac[inner_idx, 0, 1] * jac[inner_idx, 1, 0]
            parts.append(np.array([max(0.0, -det_o + 0.02) / 0.02, max(0.0, det_i + 0.02) / 0.02]))

        # 2. Forward ray-trace host-galaxy Einstein ring on pixel grid & convolve with Moffat PSF
        ax_p, ay_p, _ = epl_shear_deflection_and_potential(
            px_box, py_box, theta_e_arcsec=te, axis_ratio_q=qm, pa_deg_eon=pa_deg,
            gamma_slope=gamma_slope, gamma1=g1, gamma2=g2, lens_x_arcsec=xd, lens_y_arcsec=yd,
        )
        host_raw = _sersic_host_profile(px_box - ax_p, py_box - ay_p, float(beta_hat[0]), float(beta_hat[1]), h_re, h_q, h_pa)
        host_conv = fftconvolve(host_raw, psf_kern, mode="same")
        m_ring = host_conv[rmask_box]
        denom = float(np.sum((m_ring**2) * inv_var_ring))
        amp_hat = max(float(np.sum(y_ring_obs * m_ring * inv_var_ring)) / max(denom, 1e-12), 0.0)
        ring_res = (y_ring_obs - amp_hat * m_ring) / sig_ring_obs
        parts.append(ring_res)
        return np.concatenate(parts), amp_hat * host_conv, amp_hat, float(beta_hat[0]), float(beta_hat[1])

    best_sol = None
    for pa_start in (20.0, 80.0, 140.0):
        u0 = np.clip(
            np.array([te_init, 0.78, np.deg2rad(pa_start), 0.02, -0.02, xd0, yd0, 0.16, 0.80, 0.3]),
            lb + 1e-4,
            ub - 1e-4,
        )
        sol = least_squares(lambda u: _eval_model(u)[0], u0, bounds=(lb, ub), method="trf", max_nfev=120)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    full_res, ring_model_box, amp_hat, bx_f, by_f = _eval_model(best_sol.x)
    te_f, qm_f, phi_f, g1_f, g2_f, xd_f, yd_f, hre_f, hq_f, _ = [float(v) for v in best_sol.x]
    pa_mass_deg = float(np.rad2deg(phi_f) % 180.0)
    g_ext = float(np.hypot(g1_f, g2_f))
    g_pa = float((0.5 * np.rad2deg(np.arctan2(g2_f, g1_f))) % 180.0)

    params = EPLLensParameters(te_f, qm_f, pa_mass_deg, gamma_slope, g1_f, g2_f, xd_f, yd_f, bx_f, by_f, kappa_ext=0.0)
    _, _, parities = evaluate_epl_jacobian_and_parity(x_obs_arc, y_obs_arc, params)
    fermat = evaluate_epl_fermat_potential(x_obs_arc, y_obs_arc, params)
    dphi_ab = float(fermat[1] - fermat[0])

    pos_only = full_res[: 2 * n_comp] * 0.002
    rms_mas = float(np.sqrt(np.mean(pos_only**2)) * 1000.0)
    n_ring_eff = max(int(np.sum(rmask_box) / psf_corr_area), 12)
    ring_res_final = (y_ring_obs - ring_model_box[rmask_box]) / sig_ring_obs
    chi2_ring = float(np.sum(ring_res_final**2))
    red_chi2 = chi2_ring / max(n_ring_eff - 10, 1)
    dchi2_ring = chi2_null_ring - chi2_ring
    ring_snr = float(np.sqrt(max(dchi2_ring, 0.0)))

    # Estimate remaining quadrupole systematic fraction from ring constraint strength
    if n_comp >= 3:
        quad_sys = 0.0
    elif ring_snr >= 12.0 and red_chi2 < 4.0:
        quad_sys = 0.07
    elif ring_snr >= 6.0:
        quad_sys = 0.10
    else:
        quad_sys = 0.14

    if plot_path is not None:
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.6), dpi=160)
        ext = [float(px_box.max()), float(px_box.min()), float(py_box.min()), float(py_box.max())]
        v_ring = max(float(np.percentile(np.abs(y_ring_obs), 98)), 3.0 * sky_noise)

        axes[0].imshow(data[y0_b:y1_b, x0_b:x1_b], origin="lower", cmap="magma", vmin=-sky_noise, vmax=np.percentile(data[y0_b:y1_b, x0_b:x1_b], 99.5), extent=ext)
        axes[0].set_title(f"{label}\nHST {instr}/{filt} Data")

        axes[1].imshow(rdata_box, origin="lower", cmap="inferno", vmin=-0.5 * v_ring, vmax=v_ring, extent=ext)
        axes[1].set_title(f"PSF + Deflector Subtracted\n(Ring SNR = {ring_snr:.1f})")

        axes[2].imshow(ring_model_box, origin="lower", cmap="inferno", vmin=-0.5 * v_ring, vmax=v_ring, extent=ext)
        axes[2].set_title(f"EPL+Shear Lensed Host\nq={qm_f:.2f}, PA={pa_mass_deg:.0f}°, γ={g_ext:.3f}")

        norm_res = np.where(rmask_box, (rdata_box - ring_model_box) / ring_sigma_box, np.nan)
        axes[3].imshow(norm_res, origin="lower", cmap="coolwarm", vmin=-4.0, vmax=4.0, extent=ext)
        axes[3].set_title(f"Normalized Ring Residual\n(χ²/ν = {red_chi2:.2f}, Δφ_AB={dphi_ab:+.3f})")

        for ax in axes:
            ax.scatter(x_obs_arc, y_obs_arc, c="cyan", s=26, marker="+", linewidths=1.2)
            ax.scatter([xd_f], [yd_f], c="lime", s=24, marker="x", linewidths=1.2)
            ax.set_xlabel("ΔRA (arcsec)")
        axes[0].set_ylabel("ΔDec (arcsec)")
        fig.tight_layout()
        fig.savefig(plot_path, bbox_inches="tight")
        plt.close(fig)

    return EinsteinRingFitResult(
        lens_source_id=int(lens_source_id),
        label=label,
        instrument=instr,
        filter_name=filt,
        theta_e_arcsec=te_f,
        q_mass=qm_f,
        pa_mass_deg_eon=pa_mass_deg,
        gamma_ext=g_ext,
        gamma_ext_pa_deg_eon=g_pa,
        gamma1=g1_f,
        gamma2=g2_f,
        lens_x_arcsec=xd_f,
        lens_y_arcsec=yd_f,
        source_x_arcsec=bx_f,
        source_y_arcsec=by_f,
        host_re_arcsec=hre_f,
        host_q=hq_f,
        ring_snr=ring_snr,
        ring_reduced_chi2=red_chi2,
        delta_chi2_ring_vs_null=dchi2_ring,
        delta_fermat_ab_arcsec2=dphi_ab,
        quadrupole_sys_frac_est=quad_sys,
        parities=tuple(parities),
        astrom_rms_mas=rms_mas,
    )
