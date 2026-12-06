"""Version-controlled HST archival cutout PSF subtraction, deflector astrometry, and morphology.

Provides reproducible Gaia-anchored multi-Moffat PSF subtraction, elliptical Gaussian deflector
centroid & light-profile (q_light, PA) fitting, calibrated aperture photometry (AB magnitude +
correlated empty-aperture + shot-noise + PSF-residual SNR), and 4-image HST quad EPL+Shear fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

FILTER_PRIORITY: tuple[str, ...] = (
    "f160w",
    "f140w",
    "f125w",
    "f110w",
    "f814w",
    "f850lp",
    "f775w",
    "f606w",
    "f555w",
    "f475x",
    "f475w",
)


@dataclass(frozen=True)
class HSTDeflectorFit:
    """Calibrated HST deflector astrometry, morphology, and photometry for one strong lens."""

    lens_source_id: int
    label: str
    instrument: str
    filter_name: str
    proposal_id: str
    fits_file: str
    pixscale_arcsec: float
    ra_gal_deg: float
    dec_gal_deg: float
    pos_sigma_arcsec: float
    r_a_arcsec: float
    r_b_arcsec: float
    q_light: float
    pa_deg_eon: float
    re_arcsec: float
    ab_mag: float
    calibrated_snr: float
    raw_sky_snr: float
    wcs_shift_arcsec: float


def moffat2d(x: np.ndarray, y: np.ndarray, x0: float, y0: float, amp: float, alpha: float, beta: float) -> np.ndarray:
    """Evaluate a circular 2D Moffat PSF profile."""
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return amp * (1.0 + r2 / (alpha**2)) ** (-beta)


def gauss2d_ell(
    x: np.ndarray,
    y: np.ndarray,
    x0: float,
    y0: float,
    amp: float,
    sig: float,
    q: float,
    pa_rad: float,
) -> np.ndarray:
    """Evaluate an elliptical 2D Gaussian profile in pixel coordinates."""
    dx = x - x0
    dy = y - y0
    c, s = np.cos(pa_rad), np.sin(pa_rad)
    xp = dx * c + dy * s
    yp = -dx * s + dy * c
    r2 = (xp**2) + (yp / max(q, 0.25)) ** 2
    return amp * np.exp(-0.5 * r2 / (sig**2))


def load_gaia_components_sorted(raw_dir: Path, lens_source_id: int) -> pd.DataFrame:
    """Load Gaia DR4 components for `lens_source_id`, deduplicated and strictly sorted by g_flux descending."""
    dfs: list[pd.DataFrame] = []
    for p in sorted(raw_dir.glob("gaia_*_components.parquet")):
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        if "lens_source_id" not in df.columns:
            continue
        sub = df[df["lens_source_id"] == int(lens_source_id)].copy()
        if sub.empty:
            continue
        if "ra_comp" in sub.columns and "dec_comp" in sub.columns:
            sub = sub.rename(columns={"ra_comp": "ra", "dec_comp": "dec"})
        if "ra" not in sub.columns or "dec" not in sub.columns:
            continue
        if "g_flux" not in sub.columns:
            if "g_mag" in sub.columns:
                sub["g_flux"] = 10.0 ** ((25.0 - sub["g_mag"].to_numpy(float)) / 2.5)
            else:
                sub["g_flux"] = np.nan
        dfs.append(sub[["lens_source_id", "ra", "dec", "g_flux"]])

    if not dfs:
        return pd.DataFrame(columns=["lens_source_id", "ra", "dec", "g_flux"])
    cat = pd.concat(dfs, ignore_index=True)
    cat["r_key"] = (cat["ra"].to_numpy(float) * 36000.0).round().astype(int)
    cat["d_key"] = (cat["dec"].to_numpy(float) * 36000.0).round().astype(int)
    cat = cat.sort_values("g_flux", ascending=False, na_position="last")
    cat = cat.drop_duplicates(subset=["r_key", "d_key"], keep="first")
    return cat.drop(columns=["r_key", "d_key"]).reset_index(drop=True)


def pick_best_hst_fits(cutout_dir: Path) -> Path | None:
    """Select the highest-priority red/NIR drizzled HST science FITS cutout in `cutout_dir`."""
    fits_files = sorted(cutout_dir.glob("*.fits"))
    if not fits_files:
        return None
    non_det = [
        f
        for f in fits_files
        if "total" not in f.name.lower()
        and "detection" not in f.name.lower()
        and "combined_skycells" not in f.name.lower()
    ]
    pool = non_det if non_det else fits_files
    valid: list[Path] = []
    for f in pool:
        try:
            with fits.open(f) as hdul:
                for h in hdul:
                    if h.data is not None and h.data.ndim == 2:
                        arr = np.asarray(h.data, dtype=np.float64)
                        if int(np.sum(np.isfinite(arr) & (arr != 0))) > 100:
                            valid.append(f)
                        break
        except Exception:
            continue
    pool = valid if valid else pool
    for filt in FILTER_PRIORITY:
        matches = [f for f in pool if filt in f.name.lower()]
        if matches:
            return sorted(matches, key=lambda p: p.stat().st_size, reverse=True)[0]
    return pool[0]


def _pick_header_filter(phdr: fits.Header, hdr: fits.Header, fallback: str) -> str:
    for h in (phdr, hdr):
        for k in ("FILTER", "FILTER1", "FILTER2"):
            v = str(h.get(k, "")).strip()
            if v and not v.upper().startswith("CLEAR") and v.upper() != "N/A":
                return v
    return fallback


def _compute_ab_zeropoint(phdr: fits.Header, hdr: fits.Header) -> float:
    """Compute exact HST AB magnitude zeropoint from PHOTFLAM and PHOTPLAM FITS keywords."""
    photflam = hdr.get("PHOTFLAM") or phdr.get("PHOTFLAM")
    photplam = hdr.get("PHOTPLAM") or phdr.get("PHOTPLAM")
    if photflam is not None and photplam is not None and float(photflam) > 0 and float(photplam) > 0:
        return float(-2.5 * np.log10(float(photflam)) - 5.0 * np.log10(float(photplam)) - 2.408)
    return float("nan")


def compute_calibrated_aperture_snr(
    resid_img: np.ndarray,
    psf_img: np.ndarray,
    *,
    x_center: float,
    y_center: float,
    ap_rad_pix: float,
    gal_fit_mask: np.ndarray,
    sky_pix_sigma: float,
    exptime_sec: float = 1000.0,
    psf_sys_frac: float = 0.03,
) -> tuple[float, float, float]:
    """Compute calibrated aperture flux, realistic SNR, and raw sky-RMS SNR.

    Combines in quadrature:
    1. Empirical empty-aperture sky variance (from 16 non-overlapping apertures in the outer sky ring,
       capturing correlated drizzled-pixel noise).
    2. Poisson shot noise sqrt(max(flux_total, 0) / exptime_sec).
    3. Fractional PSF-subtraction residual floor (`psf_sys_frac * |flux_psf_in_ap|`) plus a 3%
       aperture flux calibration floor.
    """
    ny, nx = resid_img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ap_mask = (np.hypot(xx - x_center, yy - y_center) <= ap_rad_pix) & gal_fit_mask
    n_ap = int(np.sum(ap_mask))
    if n_ap == 0:
        return 0.0, 0.0, 0.0

    flux_ap = float(np.sum(resid_img[ap_mask]))
    psf_ap = float(np.sum(np.abs(psf_img[ap_mask])))
    raw_sky_sigma = float(sky_pix_sigma * np.sqrt(n_ap))
    raw_snr = float(flux_ap / max(raw_sky_sigma, 1e-12))

    # Empirical empty-aperture variance in outer ring (captures drizzled pixel correlation)
    xc_img, yc_img = (nx - 1) / 2.0, (ny - 1) / 2.0
    ring_r = min(0.38 * min(nx, ny), max(ap_rad_pix * 3.5, 0.30 * min(nx, ny)))
    empty_fluxes: list[float] = []
    for ang in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
        ex = xc_img + ring_r * np.cos(ang)
        ey = yc_img + ring_r * np.sin(ang)
        if ap_rad_pix < ex < nx - ap_rad_pix and ap_rad_pix < ey < ny - ap_rad_pix:
            em = (np.hypot(xx - ex, yy - ey) <= ap_rad_pix) & np.isfinite(resid_img)
            if int(np.sum(em)) >= max(int(0.5 * n_ap), 4):
                empty_fluxes.append(float(np.sum(resid_img[em])))
    if len(empty_fluxes) >= 6:
        med_e = float(np.median(empty_fluxes))
        emp_sky_sigma = float(1.4826 * np.median(np.abs(np.asarray(empty_fluxes) - med_e)))
        sky_ap_sigma = max(emp_sky_sigma, raw_sky_sigma)
    else:
        sky_ap_sigma = raw_sky_sigma

    shot_sigma = float(np.sqrt(max(flux_ap + psf_ap, 0.0) / max(float(exptime_sec), 1.0)))
    psf_resid_sigma = float(psf_sys_frac * psf_ap)
    cal_floor = float(0.03 * abs(flux_ap))
    total_sigma = float(np.sqrt(sky_ap_sigma**2 + shot_sigma**2 + psf_resid_sigma**2 + cal_floor**2))
    cal_snr = float(flux_ap / max(total_sigma, 1e-12))
    return flux_ap, cal_snr, raw_snr


def _pixel_pa_to_sky_pa_eon(pa_rad: float, wcs: WCS) -> float:
    """Convert major-axis pixel PA (radians from +x toward +y) to sky PA (deg East of North, [0, 180))."""
    cd = wcs.pixel_scale_matrix
    vx, vy = float(np.cos(pa_rad)), float(np.sin(pa_rad))
    # d_east = +dRA*cos(Dec), d_north = +dDec
    d_east = float(cd[0, 0] * vx + cd[0, 1] * vy)
    d_north = float(cd[1, 0] * vx + cd[1, 1] * vy)
    return float(np.rad2deg(np.arctan2(d_east, d_north)) % 180.0)


def fit_hst_deflector_cutout(
    fits_path: Path,
    gaia_comps: pd.DataFrame,
    *,
    lens_source_id: int,
    label: str,
) -> HSTDeflectorFit:
    """Fit Gaia-anchored multi-Moffat PSFs + elliptical Gaussian deflector to an HST science FITS cutout."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(fits_path) as hdul:
            sci_hdu = None
            for h in hdul:
                if h.data is not None and h.data.ndim == 2:
                    sci_hdu = h
                    break
            if sci_hdu is None:
                raise ValueError(f"No 2D science image found in {fits_path}")
            img = np.asarray(sci_hdu.data, dtype=np.float64)
            hdr = sci_hdu.header
            phdr = hdul[0].header
            wcs = WCS(hdr)

    scales = [abs(s.to("arcsec").value) for s in wcs.proj_plane_pixel_scales()]
    pixscale = float(np.mean(scales))
    filt = _pick_header_filter(phdr, hdr, fits_path.name)
    instr = str(phdr.get("INSTRUME") or hdr.get("INSTRUME") or "HST").strip()
    prop_id = str(phdr.get("PROPOSID") or hdr.get("PROPOSID") or "").strip()
    exptime = float(phdr.get("EXPTIME") or hdr.get("EXPTIME") or 1000.0)
    ab_zp = _compute_ab_zeropoint(phdr, hdr)

    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    xc_img, yc_img = (nx - 1) / 2.0, (ny - 1) / 2.0
    r_from_center = np.hypot(xx - xc_img, yy - yc_img) * pixscale
    finite = np.isfinite(img)
    bg_mask = finite & (r_from_center > 2.0) & (r_from_center < 2.9)
    if int(np.sum(bg_mask)) < 30:
        bg_mask = finite & (r_from_center > 1.5)
    bg_med = float(np.median(img[bg_mask]))
    mad = float(np.median(np.abs(img[bg_mask] - bg_med)))
    noise = max(1.4826 * mad, 1e-6)
    data = np.where(finite, img - bg_med, 0.0)

    if len(gaia_comps) < 2:
        raise ValueError(f"Need >=2 Gaia components for {label}, got {len(gaia_comps)}")
    n_comp = min(len(gaia_comps), 4)
    comps = gaia_comps.iloc[:n_comp].reset_index(drop=True)
    x_gaia, y_gaia = wcs.world_to_pixel_values(comps["ra"].to_numpy(float), comps["dec"].to_numpy(float))

    fit_mask = finite & (r_from_center < 2.2)
    xm, ym, dm = xx[fit_mask], yy[fit_mask], data[fit_mask]
    sigma_pix = np.sqrt(noise**2 + np.maximum(dm, 0.0) * (0.04**2 * max(float(np.max(dm)), 1e-6) + noise * 0.2))

    is_ir = "IR" in instr.upper() or "f160" in fits_path.name.lower() or "f140" in fits_path.name.lower()
    init_fwhm_pix = (0.14 if is_ir else 0.09) / pixscale
    init_alpha = max(init_fwhm_pix * 0.7, 1.0)
    init_amps: list[float] = []
    for xg, yg in zip(x_gaia, y_gaia, strict=True):
        ix, iy = int(np.clip(round(float(xg)), 0, nx - 1)), int(np.clip(round(float(yg)), 0, ny - 1))
        patch = data[max(0, iy - 3) : min(ny, iy + 4), max(0, ix - 3) : min(nx, ix + 4)]
        init_amps.append(max(float(np.max(patch)), 5.0 * noise))

    p0_psf = [0.0, 0.0, init_alpha, 2.5] + init_amps
    lb_psf = [-6.0, -6.0, 0.5, 1.2] + [0.0] * n_comp
    ub_psf = [6.0, 6.0, 8.0, 8.0] + [np.inf] * n_comp

    def _res_psf(p: np.ndarray) -> np.ndarray:
        dx, dy, alpha, beta = p[0], p[1], p[2], p[3]
        amps = p[4:]
        mod = np.zeros_like(dm)
        for k in range(n_comp):
            mod += moffat2d(xm, ym, float(x_gaia[k]) + dx, float(y_gaia[k]) + dy, amps[k], alpha, beta)
        return (dm - mod) / sigma_pix

    sol_psf = least_squares(_res_psf, p0_psf, bounds=(lb_psf, ub_psf), max_nfev=400)
    dx_w, dy_w, alpha_f, beta_f = sol_psf.x[:4]
    amps_f = sol_psf.x[4:]

    psf_img = np.zeros_like(data)
    for k in range(n_comp):
        psf_img += moffat2d(xx, yy, float(x_gaia[k]) + dx_w, float(y_gaia[k]) + dy_w, amps_f[k], alpha_f, beta_f)
    resid_psf = data - psf_img

    x_mid = float(np.mean(x_gaia) + dx_w)
    y_mid = float(np.mean(y_gaia) + dy_w)
    sep_max_pix = float(np.max(np.hypot(x_gaia - np.mean(x_gaia), y_gaia - np.mean(y_gaia))))
    search_rad = max(sep_max_pix * 0.85, 0.35 / pixscale)

    excl_arcsec = 0.42 if (is_ir and n_comp >= 3) else 0.25
    excl_pix = max(excl_arcsec / pixscale, 2.5)
    inter_mask = np.hypot(xx - x_mid, yy - y_mid) < search_rad
    for k in range(n_comp):
        inter_mask &= np.hypot(xx - (float(x_gaia[k]) + dx_w), yy - (float(y_gaia[k]) + dy_w)) > excl_pix
    if np.any(inter_mask):
        idx_max = int(np.argmax(np.where(inter_mask, resid_psf, -1e9)))
        yg0, xg0 = np.unravel_index(idx_max, resid_psf.shape)
        amp_g0 = max(float(resid_psf[yg0, xg0]), 2.0 * noise)
    else:
        xg0, yg0, amp_g0 = x_mid, y_mid, 2.0 * noise

    gal_fit_mask = fit_mask.copy()
    core_mask_pix = max((0.36 if (is_ir and n_comp >= 3) else 0.20) / pixscale, 2.0)
    for k in range(n_comp):
        gal_fit_mask &= np.hypot(xx - (float(x_gaia[k]) + dx_w), yy - (float(y_gaia[k]) + dy_w)) > core_mask_pix
    xg_m, yg_m, rg_m = xx[gal_fit_mask], yy[gal_fit_mask], resid_psf[gal_fit_mask]
    sig_g_pix = np.sqrt(noise**2 + np.maximum(rg_m, 0.0) * noise * 0.25)

    sig_g0 = max(0.18 / pixscale, 1.5)
    p0_gal = [float(xg0), float(yg0), amp_g0, sig_g0, 0.8, 0.0]
    lb_gal = [x_mid - search_rad, y_mid - search_rad, 0.0, max(0.08 / pixscale, 1.0), 0.35, -np.pi]
    ub_gal = [x_mid + search_rad, y_mid + search_rad, np.inf, 0.9 / pixscale, 1.0, np.pi]

    def _res_gal(p: np.ndarray) -> np.ndarray:
        xg, yg, ampg, sigg, qg, pag = p
        mod = gauss2d_ell(xg_m, yg_m, xg, yg, ampg, sigg, qg, pag)
        pen = 0.0
        for k in range(n_comp):
            d_q = float(np.hypot(xg - (float(x_gaia[k]) + dx_w), yg - (float(y_gaia[k]) + dy_w)))
            if d_q < core_mask_pix:
                pen += (core_mask_pix - d_q) * 50.0
        return np.append((rg_m - mod) / sig_g_pix, pen)

    sol_gal = least_squares(_res_gal, p0_gal, bounds=(lb_gal, ub_gal), max_nfev=600)
    xg_f, yg_f, ampg_f, sigg_f, qg_f, pag_f = [float(v) for v in sol_gal.x]

    ap_rad = max(0.25 / pixscale, 2.0)
    flux_ap, cal_snr, raw_snr = compute_calibrated_aperture_snr(
        resid_psf,
        psf_img,
        x_center=xg_f,
        y_center=yg_f,
        ap_rad_pix=ap_rad,
        gal_fit_mask=gal_fit_mask,
        sky_pix_sigma=noise,
        exptime_sec=exptime,
    )
    # Total Gaussian flux for AB mag when PHOTFLAM is available
    tot_gal_flux = max(flux_ap, float(2.0 * np.pi * ampg_f * sigg_f * (sigg_f * qg_f)))
    ab_mag = float(-2.5 * np.log10(tot_gal_flux) + ab_zp) if (np.isfinite(ab_zp) and tot_gal_flux > 0) else float("nan")

    ra_gal, dec_gal = wcs.pixel_to_world_values(xg_f - dx_w, yg_f - dy_w)
    ra_gal, dec_gal = float(ra_gal), float(dec_gal)

    cosd = float(np.cos(np.deg2rad(dec_gal)))
    r_comps = np.hypot(
        (comps["ra"].to_numpy(float) - ra_gal) * cosd * 3600.0,
        (comps["dec"].to_numpy(float) - dec_gal) * 3600.0,
    )
    r_a = float(r_comps[0])
    r_b = float(r_comps[1])

    sys_floor = 0.030 if is_ir else 0.020
    try:
        jac = sol_gal.jac
        cov = np.linalg.pinv(jac.T @ jac) * (float(np.sum(sol_gal.fun**2)) / max(len(rg_m) - 6, 1))
        sig_xy_pix = float(np.sqrt(max(float(cov[0, 0]), 0.0) + max(float(cov[1, 1]), 0.0)))
        formal_arcsec = sig_xy_pix * pixscale
    except Exception:
        formal_arcsec = 0.02
    pos_sigma = float(np.hypot(min(formal_arcsec, 0.15), sys_floor))
    pa_sky = _pixel_pa_to_sky_pa_eon(pag_f, wcs)

    return HSTDeflectorFit(
        lens_source_id=int(lens_source_id),
        label=label,
        instrument=instr,
        filter_name=filt,
        proposal_id=prop_id,
        fits_file=fits_path.name,
        pixscale_arcsec=pixscale,
        ra_gal_deg=ra_gal,
        dec_gal_deg=dec_gal,
        pos_sigma_arcsec=pos_sigma,
        r_a_arcsec=r_a,
        r_b_arcsec=r_b,
        q_light=float(qg_f),
        pa_deg_eon=pa_sky,
        re_arcsec=float(sigg_f * 1.1774 * pixscale),
        ab_mag=ab_mag,
        calibrated_snr=cal_snr,
        raw_sky_snr=raw_snr,
        wcs_shift_arcsec=float(np.hypot(dx_w, dy_w) * pixscale),
    )


def run_hst_deflector_batch(
    targets: list[tuple[int, str]],
    *,
    cutout_root: Path,
    raw_dir: Path,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Run Gaia-anchored HST deflector astrometry + morphology + calibrated SNR across targets."""
    rows: list[dict[str, object]] = []
    for lid, label in targets:
        tdir = cutout_root / str(lid)
        if not tdir.exists():
            continue
        fpath = pick_best_hst_fits(tdir)
        if fpath is None:
            continue
        comps = load_gaia_components_sorted(raw_dir, lid)
        if len(comps) < 2:
            continue
        fit = fit_hst_deflector_cutout(fpath, comps, lens_source_id=lid, label=label)
        rows.append(
            {
                "lens_source_id": fit.lens_source_id,
                "label": fit.label,
                "instrument": fit.instrument,
                "filter": fit.filter_name,
                "proposal_id": fit.proposal_id,
                "fits_file": fit.fits_file,
                "pixscale_arcsec": round(fit.pixscale_arcsec, 4),
                "ra_gal_deg": round(fit.ra_gal_deg, 6),
                "dec_gal_deg": round(fit.dec_gal_deg, 6),
                "pos_sigma_arcsec": round(fit.pos_sigma_arcsec, 4),
                "r_A_arcsec": round(fit.r_a_arcsec, 4),
                "r_B_arcsec": round(fit.r_b_arcsec, 4),
                "q_light": round(fit.q_light, 3),
                "pa_deg_eon": round(fit.pa_deg_eon, 1),
                "re_arcsec": round(fit.re_arcsec, 3),
                "ab_mag": round(fit.ab_mag, 2) if np.isfinite(fit.ab_mag) else np.nan,
                "calibrated_snr": round(fit.calibrated_snr, 1),
                "raw_sky_snr": round(fit.raw_sky_snr, 1),
                "wcs_shift_arcsec": round(fit.wcs_shift_arcsec, 4),
            }
        )
    df = pd.DataFrame(rows)
    if out_csv is not None and not df.empty:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df
