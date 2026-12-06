"""DESI Legacy Imaging Surveys DR10 archival Tractor & FITS cutout client.

Queries world-public Legacy Survey DR10 endpoints (`cat.fits` and `fits-cutout` for
`ls-dr10`, `ls-dr10-model`, and `ls-dr10-resid`) to test strong-lens candidates for:
1. Intervening red lensing galaxies (`REX`/`DEV`/`EXP`/`SER` extended profiles or a 3rd
   Tractor component / red `ls-dr10-resid` excess between Gaia Components A and B).
2. Non-stellar mid-infrared WISE AGN colors (`W1 - W2` in Vega & AB magnitudes).
3. Chromatic or morphological stellar/galaxy contaminants prior to 4m-8m spectroscopy.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import httpx
import matplotlib
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LEGACY_VIEWER_BASE_URL = "https://www.legacysurvey.org/viewer"

# Jarrett et al. (2011) / Cutri et al. (2012) WISE AB-to-Vega magnitude conversions:
# m_AB - m_Vega = 2.699 (W1, 3.4 um), 3.339 (W2, 4.6 um) -> (W1 - W2)_Vega = (W1 - W2)_AB + 0.640
WISE_W1_AB_MINUS_VEGA = 2.699
WISE_W2_AB_MINUS_VEGA = 3.339
WISE_W1W2_VEGA_OFFSET = WISE_W2_AB_MINUS_VEGA - WISE_W1_AB_MINUS_VEGA  # +0.640 mag

TRACTOR_SCALAR_COLUMNS = (
    "release",
    "brickid",
    "brickname",
    "objid",
    "brick_primary",
    "type",
    "ra",
    "dec",
    "ebv",
    "flux_g",
    "flux_r",
    "flux_i",
    "flux_z",
    "flux_w1",
    "flux_w2",
    "flux_ivar_g",
    "flux_ivar_r",
    "flux_ivar_i",
    "flux_ivar_z",
    "flux_ivar_w1",
    "flux_ivar_w2",
    "mw_transmission_g",
    "mw_transmission_r",
    "mw_transmission_i",
    "mw_transmission_z",
    "mw_transmission_w1",
    "mw_transmission_w2",
    "nobs_g",
    "nobs_r",
    "nobs_i",
    "nobs_z",
    "rchisq_g",
    "rchisq_r",
    "rchisq_i",
    "rchisq_z",
    "shape_r",
    "sersic",
)


def nanomaggies_to_ab_mag(
    flux_nmgy: float,
    mw_transmission: float = 1.0,
    flux_ivar: float | None = None,
    *,
    min_snr: float = 2.5,
) -> tuple[float, float, float]:
    """Convert Legacy Survey Tractor nanomaggies to extinction-corrected AB (mag, mag_err, snr)."""
    if not np.isfinite(flux_nmgy):
        return float("nan"), float("nan"), float("nan")
    trans = float(mw_transmission) if (np.isfinite(mw_transmission) and mw_transmission > 0) else 1.0
    snr = float("nan")
    if flux_ivar is not None and np.isfinite(flux_ivar) and flux_ivar > 0:
        snr = float(flux_nmgy * np.sqrt(flux_ivar))
    if flux_nmgy <= 0 or (np.isfinite(snr) and snr < min_snr):
        return float("nan"), float("nan"), snr
    flux_corr = flux_nmgy / trans
    mag = float(22.5 - 2.5 * np.log10(flux_corr))
    mag_err = float(2.5 / np.log(10.0) / snr) if (np.isfinite(snr) and snr > 0) else float("nan")
    return mag, mag_err, snr


def _angular_sep_arcsec(ra1: float, dec1: float, ra2: np.ndarray | float, dec2: np.ndarray | float) -> np.ndarray | float:
    cos_dec = np.cos(np.deg2rad(dec1))
    dra = (np.asarray(ra2) - ra1) * cos_dec * 3600.0
    ddec = (np.asarray(dec2) - dec1) * 3600.0
    sep = np.hypot(dra, ddec)
    return float(sep) if np.ndim(ra2) == 0 else sep


def parse_tractor_fits_bytes(content: bytes, *, lens_source_id: int | None = None) -> pd.DataFrame:
    """Parse Legacy Survey `cat.fits` response bytes into a clean 1D scalar DataFrame."""
    if not content or len(content) < 200:
        return pd.DataFrame()
    tbl = Table.read(io.BytesIO(content))
    if len(tbl) == 0:
        return pd.DataFrame()
    keep_cols = [c for c in TRACTOR_SCALAR_COLUMNS if c in tbl.colnames and tbl[c].ndim == 1]
    df = tbl[keep_cols].to_pandas()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda x: x.decode("utf-8", errors="ignore").strip() if isinstance(x, (bytes, bytearray)) else str(x).strip()
            )
    if "brick_primary" in df.columns:
        df = df[df["brick_primary"].astype(bool)].reset_index(drop=True)
    if lens_source_id is not None:
        df.insert(0, "lens_source_id", int(lens_source_id))
    return df


def unpack_cutout_fits_bytes(content: bytes) -> tuple[dict[str, np.ndarray], WCS | None]:
    """Unpack a Legacy Survey multi-band FITS cutout into `{band: 2D array}` and celestial 2D WCS."""
    if not content or len(content) < 500:
        return {}, None
    with fits.open(io.BytesIO(content)) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float64)
        hdr = hdul[0].header
        bands_str = str(hdr.get("BANDS", "") or "").strip()
        wcs_2d = WCS(hdr).celestial
        band_map: dict[str, np.ndarray] = {}
        if data.ndim == 3:
            for idx in range(data.shape[0]):
                b_name = hdr.get(f"BAND{idx}") or (bands_str[idx] if idx < len(bands_str) else str(idx))
                band_map[str(b_name).strip().lower()] = data[idx].copy()
        elif data.ndim == 2:
            b_name = bands_str or "r"
            band_map[b_name.lower()] = data.copy()
        return band_map, wcs_2d


def measure_inter_image_residual_snr(
    resid_bands: dict[str, np.ndarray],
    wcs_2d: WCS | None,
    *,
    ra_a: float,
    dec_a: float,
    ra_b: float,
    dec_b: float,
    aperture_arcsec: float = 0.65,
    pixscale_arcsec: float = 0.20,
) -> dict[str, float]:
    """Measure unmodeled red (i+z or r+z) Tractor residual excess between Components A and B."""
    red_keys = [b for b in ("i", "z", "r") if b in resid_bands]
    if not red_keys or wcs_2d is None:
        return {
            "inter_resid_red_snr": float("nan"),
            "peak_resid_red_snr": float("nan"),
            "inter_resid_blue_minus_red": float("nan"),
        }

    stack_list = [resid_bands[b] for b in red_keys[:2]]
    red_stack = np.nanmean(np.stack(stack_list, axis=0), axis=0)
    ny, nx = red_stack.shape

    # Robust sky background sigma from outer border (> 3.5" from center)
    yy, xx = np.indices((ny, nx), dtype=float)
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    r_center_arcsec = np.hypot(xx - cx, yy - cy) * pixscale_arcsec
    sky_pixels = red_stack[(r_center_arcsec >= 3.5) & np.isfinite(red_stack)]
    if len(sky_pixels) < 20:
        sky_pixels = red_stack[np.isfinite(red_stack)]
    sky_med = float(np.median(sky_pixels))
    sky_sigma = float(1.4826 * np.median(np.abs(sky_pixels - sky_med)))
    if sky_sigma <= 0:
        return {
            "inter_resid_red_snr": float("nan"),
            "peak_resid_red_snr": float("nan"),
            "inter_resid_blue_minus_red": float("nan"),
        }

    ra_mid = 0.5 * (ra_a + ra_b)
    dec_mid = 0.5 * (dec_a + dec_b)
    x_mid, y_mid = wcs_2d.world_to_pixel_values(ra_mid, dec_mid)
    ap_mask = np.hypot(xx - float(x_mid), yy - float(y_mid)) * pixscale_arcsec <= aperture_arcsec
    ap_vals = red_stack[ap_mask & np.isfinite(red_stack)]
    if len(ap_vals) == 0:
        inter_snr = float("nan")
    else:
        flux_ap = float(np.sum(ap_vals - sky_med))
        # Empirical empty-aperture variance in outer sky annulus captures correlated coadd pixel noise
        empty_sums: list[float] = []
        r_ring_pix = max(4.2 / pixscale_arcsec, 12.0)
        ap_rad_pix = max(aperture_arcsec / pixscale_arcsec, 1.5)
        for ang in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            ex = cx + r_ring_pix * np.cos(ang)
            ey = cy + r_ring_pix * np.sin(ang)
            if ap_rad_pix < ex < nx - ap_rad_pix and ap_rad_pix < ey < ny - ap_rad_pix:
                em = (np.hypot(xx - ex, yy - ey) <= ap_rad_pix) & np.isfinite(red_stack)
                if int(np.sum(em)) >= max(int(0.5 * len(ap_vals)), 3):
                    empty_sums.append(float(np.sum(red_stack[em] - sky_med)))
        if len(empty_sums) >= 6:
            med_e = float(np.median(empty_sums))
            emp_sigma = float(1.4826 * np.median(np.abs(np.asarray(empty_sums) - med_e)))
            ap_sigma = max(emp_sigma, sky_sigma * float(np.sqrt(len(ap_vals))))
        else:
            ap_sigma = sky_sigma * float(np.sqrt(len(ap_vals)))
        # Include 3% systematic PSF-residual floor so bright residuals cannot inflate SNR unboundedly
        tot_sigma = float(np.hypot(ap_sigma, 0.03 * abs(flux_ap)))
        inter_snr = float(flux_ap / max(tot_sigma, 1e-12))

    inner_vals = red_stack[(r_center_arcsec <= 2.2) & np.isfinite(red_stack)]
    peak_snr = float(np.max(inner_vals - sky_med) / sky_sigma) if len(inner_vals) else float("nan")

    g_minus_red = float("nan")
    if "g" in resid_bands and len(ap_vals) > 0:
        g_ap = resid_bands["g"][ap_mask & np.isfinite(resid_bands["g"])]
        if len(g_ap) > 0:
            g_minus_red = float(np.mean(ap_vals) - np.mean(g_ap))

    return {
        "inter_resid_red_snr": inter_snr,
        "peak_resid_red_snr": peak_snr,
        "inter_resid_red_minus_g_nmgy": g_minus_red,
    }


def summarize_legacy_system(
    tractor_df: pd.DataFrame,
    *,
    lens_source_id: int,
    name: str,
    ra_a: float,
    dec_a: float,
    ra_b: float,
    dec_b: float,
    resid_bands: dict[str, np.ndarray] | None = None,
    wcs_2d: WCS | None = None,
    match_radius_arcsec: float = 0.65,
    pixscale_arcsec: float = 0.20,
) -> dict[str, object]:
    """Build physical archival deflector, color, and WISE AGN diagnostics for one system."""
    sep_ab = float(_angular_sep_arcsec(ra_a, dec_a, ra_b, dec_b))
    ra_mid = 0.5 * (ra_a + ra_b)
    dec_mid = 0.5 * (dec_a + dec_b)

    resid_metrics = measure_inter_image_residual_snr(
        resid_bands or {},
        wcs_2d,
        ra_a=ra_a,
        dec_a=dec_a,
        ra_b=ra_b,
        dec_b=dec_b,
        pixscale_arcsec=pixscale_arcsec,
    )

    base: dict[str, object] = {
        "lens_source_id": int(lens_source_id),
        "name": name,
        "sep_ab_arcsec": sep_ab,
        "dr10_n_sources_6arcsec": 0,
        "has_dr10_coverage": bool(not tractor_df.empty or bool(resid_bands)),
        "type_a": "NONE",
        "type_b": "NONE",
        "shape_r_a": float("nan"),
        "shape_r_b": float("nan"),
        "mag_g_a": float("nan"),
        "mag_r_a": float("nan"),
        "mag_i_a": float("nan"),
        "mag_z_a": float("nan"),
        "mag_g_b": float("nan"),
        "mag_r_b": float("nan"),
        "mag_i_b": float("nan"),
        "mag_z_b": float("nan"),
        "g_minus_r_a": float("nan"),
        "g_minus_r_b": float("nan"),
        "g_minus_i_a": float("nan"),
        "g_minus_i_b": float("nan"),
        "g_minus_z_a": float("nan"),
        "g_minus_z_b": float("nan"),
        "r_minus_z_a": float("nan"),
        "r_minus_z_b": float("nan"),
        "delta_g_minus_r": float("nan"),
        "delta_g_minus_i": float("nan"),
        "delta_g_minus_z": float("nan"),
        "delta_r_minus_z": float("nan"),
        "w1_ab_sys": float("nan"),
        "w2_ab_sys": float("nan"),
        "w1_minus_w2_ab": float("nan"),
        "w1_minus_w2_vega": float("nan"),
        "wise_snr_w1": float("nan"),
        "wise_snr_w2": float("nan"),
        "is_wise_agn": False,
        "has_third_inter_source": False,
        "third_source_type": "",
        "third_source_sep_mid_arcsec": float("nan"),
        "third_source_mag_r": float("nan"),
        "third_source_mag_z": float("nan"),
        "has_extended_morphology": False,
        **resid_metrics,
        "legacy_verdict": "NO_DR10_COVERAGE",
    }

    if tractor_df.empty:
        if resid_bands:
            base["legacy_verdict"] = "IMAGE_ONLY_NO_TRACTOR"
        return base

    df = tractor_df.copy()
    df["sep_a"] = _angular_sep_arcsec(ra_a, dec_a, df["ra"].to_numpy(float), df["dec"].to_numpy(float))
    df["sep_b"] = _angular_sep_arcsec(ra_b, dec_b, df["ra"].to_numpy(float), df["dec"].to_numpy(float))
    df["sep_mid"] = _angular_sep_arcsec(ra_mid, dec_mid, df["ra"].to_numpy(float), df["dec"].to_numpy(float))
    near6 = df[df["sep_mid"] <= 6.0].copy().reset_index(drop=True)
    base["dr10_n_sources_6arcsec"] = int(len(near6))
    if near6.empty:
        return base

    idx_a = int(near6["sep_a"].idxmin()) if float(near6["sep_a"].min()) <= match_radius_arcsec else None
    rem_b = near6.drop(index=[idx_a]) if idx_a is not None else near6
    idx_b = (
        int(rem_b["sep_b"].idxmin())
        if (not rem_b.empty and float(rem_b["sep_b"].min()) <= match_radius_arcsec)
        else None
    )

    def _fill_comp(suffix: str, row: pd.Series) -> None:
        base[f"type_{suffix}"] = str(row.get("type", "NONE"))
        base[f"shape_r_{suffix}"] = float(row.get("shape_r", float("nan")))
        for b in ("g", "r", "i", "z"):
            mag, _, _ = nanomaggies_to_ab_mag(
                float(row.get(f"flux_{b}", float("nan"))),
                float(row.get(f"mw_transmission_{b}", 1.0)),
                float(row.get(f"flux_ivar_{b}", float("nan"))),
            )
            base[f"mag_{b}_{suffix}"] = mag
        mg = float(base[f"mag_g_{suffix}"])
        mr = float(base[f"mag_r_{suffix}"])
        mi = float(base[f"mag_i_{suffix}"])
        mz = float(base[f"mag_z_{suffix}"])
        if np.isfinite(mg) and np.isfinite(mr):
            base[f"g_minus_r_{suffix}"] = float(mg - mr)
        if np.isfinite(mg) and np.isfinite(mi):
            base[f"g_minus_i_{suffix}"] = float(mg - mi)
        if np.isfinite(mg) and np.isfinite(mz):
            base[f"g_minus_z_{suffix}"] = float(mg - mz)
        if np.isfinite(mr) and np.isfinite(mz):
            base[f"r_minus_z_{suffix}"] = float(mr - mz)

    matched_indices: set[int] = set()
    if idx_a is not None:
        _fill_comp("a", near6.loc[idx_a])
        matched_indices.add(idx_a)
    if idx_b is not None:
        _fill_comp("b", near6.loc[idx_b])
        matched_indices.add(idx_b)

    for cname in ("g_minus_r", "g_minus_i", "g_minus_z", "r_minus_z"):
        va, vb = float(base[f"{cname}_a"]), float(base[f"{cname}_b"])
        if np.isfinite(va) and np.isfinite(vb):
            base[f"delta_{cname}"] = float(abs(va - vb))

    # System-integrated WISE W1/W2 (WISE PSF FWHM ~ 6", so sum deblended A+B+intervening Tractor W1/W2 within 2.5")
    sys_Sources = near6[near6["sep_mid"] <= max(2.2, 0.8 * sep_ab + 1.0)]
    if not sys_Sources.empty and {"flux_w1", "flux_w2"} <= set(sys_Sources.columns):
        w1_sum = float(sys_Sources["flux_w1"].clip(lower=0.0).sum())
        w2_sum = float(sys_Sources["flux_w2"].clip(lower=0.0).sum())
        t_w1 = float(sys_Sources["mw_transmission_w1"].median()) if "mw_transmission_w1" in sys_Sources else 1.0
        t_w2 = float(sys_Sources["mw_transmission_w2"].median()) if "mw_transmission_w2" in sys_Sources else 1.0
        var_w1 = float(np.sum(1.0 / np.where(sys_Sources["flux_ivar_w1"] > 0, sys_Sources["flux_ivar_w1"], np.inf)))
        var_w2 = float(np.sum(1.0 / np.where(sys_Sources["flux_ivar_w2"] > 0, sys_Sources["flux_ivar_w2"], np.inf)))
        ivar_w1 = (1.0 / var_w1) if (var_w1 > 0 and np.isfinite(var_w1)) else float("nan")
        ivar_w2 = (1.0 / var_w2) if (var_w2 > 0 and np.isfinite(var_w2)) else float("nan")
        w1_ab, _, snr_w1 = nanomaggies_to_ab_mag(w1_sum, t_w1, ivar_w1, min_snr=3.0)
        w2_ab, _, snr_w2 = nanomaggies_to_ab_mag(w2_sum, t_w2, ivar_w2, min_snr=3.0)
        base["w1_ab_sys"] = w1_ab
        base["w2_ab_sys"] = w2_ab
        base["wise_snr_w1"] = snr_w1
        base["wise_snr_w2"] = snr_w2
        if np.isfinite(w1_ab) and np.isfinite(w2_ab):
            w1w2_ab = float(w1_ab - w2_ab)
            w1w2_vega = float(w1w2_ab + WISE_W1W2_VEGA_OFFSET)
            base["w1_minus_w2_ab"] = w1w2_ab
            base["w1_minus_w2_vega"] = w1w2_vega
            base["is_wise_agn"] = bool(w1w2_vega >= 0.65)  # Assef R90 / Stern AGN locus

    # Check for 3rd intervening deflector source near A-B midpoint
    others = near6.drop(index=list(matched_indices))
    inter = others[others["sep_mid"] <= max(1.8, 0.85 * sep_ab)]
    if not inter.empty:
        best_inter = inter.sort_values("sep_mid").iloc[0]
        base["has_third_inter_source"] = True
        base["third_source_type"] = str(best_inter.get("type", ""))
        base["third_source_sep_mid_arcsec"] = float(best_inter["sep_mid"])
        mr3, _, _ = nanomaggies_to_ab_mag(
            float(best_inter.get("flux_r", float("nan"))),
            float(best_inter.get("mw_transmission_r", 1.0)),
            float(best_inter.get("flux_ivar_r", float("nan"))),
        )
        mz3, _, _ = nanomaggies_to_ab_mag(
            float(best_inter.get("flux_z", float("nan"))),
            float(best_inter.get("mw_transmission_z", 1.0)),
            float(best_inter.get("flux_ivar_z", float("nan"))),
        )
        base["third_source_mag_r"] = mr3
        base["third_source_mag_z"] = mz3

    ext_types = {"REX", "DEV", "EXP", "SER"}
    has_ext = (
        str(base["type_a"]) in ext_types
        or str(base["type_b"]) in ext_types
        or (bool(base["has_third_inter_source"]) and str(base["third_source_type"]) in ext_types)
    )
    base["has_extended_morphology"] = has_ext

    # Physical triage verdict combining WISE AGN excess, optical colors, and deflector morphology/residual
    w1w2_v = float(base["w1_minus_w2_vega"])
    d_gr = float(base["delta_g_minus_r"])
    d_gi = float(base["delta_g_minus_i"])
    d_gz = float(base["delta_g_minus_z"])
    d_rz = float(base["delta_r_minus_z"])
    inter_snr = float(base["inter_resid_red_snr"])
    wise_stellar = np.isfinite(w1w2_v) and w1w2_v < 0.30
    strong_chromatic = (
        (np.isfinite(d_gr) and d_gr > 0.55)
        or (np.isfinite(d_gi) and d_gi > 0.75)
        or (np.isfinite(d_gz) and d_gz > 0.90)
        or (np.isfinite(d_rz) and d_rz > 0.75)
    )
    tight_achromatic = (
        str(base["type_a"]) == "PSF"
        and str(base["type_b"]) == "PSF"
        and not strong_chromatic
        and (
            (np.isfinite(d_gr) and d_gr <= 0.25)
            or (np.isfinite(d_gi) and d_gi <= 0.35)
            or (np.isfinite(d_gz) and d_gz <= 0.60)
        )
    )
    is_qso_galaxy_proj = (
        (str(base["type_b"]) in {"SER", "DEV", "EXP"} and float(base.get("shape_r_b", 0.0)) >= 0.5 and strong_chromatic)
        or (str(base["type_a"]) in {"SER", "DEV", "EXP"} and float(base.get("shape_r_a", 0.0)) >= 0.5 and strong_chromatic)
    )

    if bool(base["has_third_inter_source"]) and not wise_stellar:
        verdict = "INTERVENING_DEFLECTOR_COMPONENT"
    elif is_qso_galaxy_proj:
        verdict = "QSO_GALAXY_PAIR_PROJECTION"
    elif bool(base["is_wise_agn"]) and (has_ext or (np.isfinite(inter_snr) and inter_snr >= 3.0)):
        verdict = "WISE_AGN_WITH_EXTENDED_OR_RESIDUAL_HOST"
    elif bool(base["is_wise_agn"]) and not strong_chromatic:
        verdict = "CLEAN_ACHROMATIC_WISE_AGN_PAIR"
    elif bool(base["is_wise_agn"]) and strong_chromatic:
        verdict = "REDDENED_OR_BLENDED_CHROMATIC_WISE_AGN"
    elif tight_achromatic and np.isfinite(inter_snr) and inter_snr >= 2.5:
        verdict = "ACHROMATIC_HIGHZ_QSO_PAIR_WITH_RESIDUAL"
    elif tight_achromatic:
        verdict = "ACHROMATIC_OPTICAL_QSO_PAIR"
    elif wise_stellar and strong_chromatic:
        verdict = "STELLAR_CHANCE_ALIGNMENT_CONTAMINANT"
    elif wise_stellar:
        verdict = "LOW_WISE_EXCESS_CHECK_HIGH_Z_OR_STAR"
    else:
        verdict = "OPTICAL_PAIR_FAINT_WISE"

    base["legacy_verdict"] = verdict
    return base


def _lupton_like_rgb(bands: dict[str, np.ndarray], *, stretch: float = 0.03, Q: float = 8.0) -> np.ndarray:
    """Build a crisp asinh color composite from Legacy Survey nanomaggie planes."""
    r_plane = bands.get("z", bands.get("i", bands.get("r")))
    g_plane = bands.get("r", bands.get("i", bands.get("g")))
    b_plane = bands.get("g", bands.get("r"))
    if r_plane is None or g_plane is None or b_plane is None:
        any_plane = next(iter(bands.values()))
        norm = np.arcsinh(any_plane / stretch)
        norm = (norm - np.nanpercentile(norm, 5)) / max(float(np.nanpercentile(norm, 99.5) - np.nanpercentile(norm, 5)), 1e-6)
        return np.clip(np.stack([norm, norm, norm], axis=-1), 0.0, 1.0)

    # Standard Legacy Survey relative color balance (g, r, z/i)
    R = np.nan_to_num(r_plane, nan=0.0) * 0.55
    G = np.nan_to_num(g_plane, nan=0.0) * 0.85
    B = np.nan_to_num(b_plane, nan=0.0) * 1.35
    intensity = (R + G + B) / 3.0 + 1e-12
    fac = np.arcsinh(Q * intensity / stretch) / (Q * intensity)
    rgb = np.stack([R * fac, G * fac, B * fac], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def render_legacy_dr10_panel(
    *,
    coadd_bands: dict[str, np.ndarray],
    model_bands: dict[str, np.ndarray],
    resid_bands: dict[str, np.ndarray],
    wcs_2d: WCS | None,
    tractor_df: pd.DataFrame,
    summary: dict[str, object],
    ra_a: float,
    dec_a: float,
    ra_b: float,
    dec_b: float,
    out_path: Path,
    pixscale_arcsec: float = 0.20,
    extra_components: list[tuple[str, float, float]] | None = None,
) -> Path:
    """Render 3-panel Legacy Survey DR10 diagnostic PNG (Co-add RGB, Tractor Model, Red Residual)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1), dpi=150)

    rgb_coadd = _lupton_like_rgb(coadd_bands)
    rgb_model = _lupton_like_rgb(model_bands) if model_bands else np.zeros_like(rgb_coadd)

    red_keys = [b for b in ("i", "z", "r") if b in resid_bands]
    red_resid = (
        np.nanmean(np.stack([resid_bands[b] for b in red_keys[:2]], axis=0), axis=0)
        if red_keys
        else np.zeros(rgb_coadd.shape[:2])
    )
    ny, nx = red_resid.shape
    half_fov = 0.5 * nx * pixscale_arcsec
    extent = [half_fov, -half_fov, -half_fov, half_fov]  # East left (+dRA), North up (+dDec)

    axes[0].imshow(rgb_coadd, origin="lower", extent=extent)
    axes[0].set_title(f"Legacy DR10 Co-add ({''.join(coadd_bands.keys())})", fontsize=9.5, fontweight="bold")

    axes[1].imshow(rgb_model, origin="lower", extent=extent)
    axes[1].set_title(
        f"Tractor Model (A:{summary.get('type_a')}, B:{summary.get('type_b')})",
        fontsize=9.5,
        fontweight="bold",
    )

    vmax = max(float(np.nanpercentile(np.abs(red_resid), 99.0)), 0.015)
    im2 = axes[2].imshow(red_resid, origin="lower", extent=extent, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    axes[2].set_title(
        f"Red ({'+'.join(red_keys[:2])}) Residual | Mid S/N={summary.get('inter_resid_red_snr', float('nan')):.1f}",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03, label="nmgy / pix")

    # Convert Gaia A, B and Tractor positions into arcsec offsets relative to cutout center
    if wcs_2d is not None:
        ra0, dec0 = wcs_2d.pixel_to_world_values((nx - 1) / 2.0, (ny - 1) / 2.0)
        ra0, dec0 = float(ra0), float(dec0)
    else:
        ra0, dec0 = 0.5 * (ra_a + ra_b), 0.5 * (dec_a + dec_b)
    cos_dec = float(np.cos(np.deg2rad(dec0)))

    dra_a, ddec_a = (ra_a - ra0) * cos_dec * 3600.0, (dec_a - dec0) * 3600.0
    dra_b, ddec_b = (ra_b - ra0) * cos_dec * 3600.0, (dec_b - dec0) * 3600.0

    for ax in axes:
        ax.scatter([dra_a], [ddec_a], marker="+", s=110, linewidths=1.8, color="#00ffcc", label="Gaia A")
        ax.scatter([dra_b], [ddec_b], marker="x", s=85, linewidths=1.8, color="#ffd166", label="Gaia B")
        if extra_components:
            palette = [("#80ed99", "^"), ("#ff70a6", "D"), ("#a0c4ff", "v")]
            for idx_e, (lbl_e, ra_e, dec_e) in enumerate(extra_components):
                if np.isfinite(ra_e) and np.isfinite(dec_e):
                    col_e, mk_e = palette[idx_e % len(palette)]
                    dra_e = (ra_e - ra0) * cos_dec * 3600.0
                    ddec_e = (dec_e - dec0) * 3600.0
                    ax.scatter(
                        [dra_e],
                        [ddec_e],
                        marker=mk_e,
                        s=55,
                        linewidths=1.4,
                        facecolors="none",
                        edgecolors=col_e,
                        label=f"Gaia {lbl_e}",
                    )
        if not tractor_df.empty:
            t_dra = (tractor_df["ra"].to_numpy(float) - ra0) * cos_dec * 3600.0
            t_ddec = (tractor_df["dec"].to_numpy(float) - dec0) * 3600.0
            in_box = (np.abs(t_dra) <= half_fov * 0.92) & (np.abs(t_ddec) <= half_fov * 0.92)
            for x_t, y_t, t_type in zip(
                t_dra[in_box], t_ddec[in_box], tractor_df.loc[in_box, "type"], strict=True
            ):
                is_ext = str(t_type) in {"REX", "DEV", "EXP", "SER"}
                ax.scatter(
                    [x_t],
                    [y_t],
                    facecolors="none",
                    edgecolors="#ff4d6d" if is_ext else "#ffffff",
                    marker="s" if is_ext else "o",
                    s=70 if is_ext else 42,
                    linewidths=1.0,
                    alpha=0.85,
                )
        ax.set_xlim(half_fov, -half_fov)
        ax.set_ylim(-half_fov, half_fov)
        ax.set_xlabel("ΔRA (arcsec, E left)", fontsize=8.5)
    axes[0].set_ylabel("ΔDec (arcsec, N up)", fontsize=8.5)
    axes[0].legend(loc="upper right", fontsize=7.5, framealpha=0.65)

    w1w2_v = summary.get("w1_minus_w2_vega", float("nan"))
    w_txt = f"W1-W2(Vega)={w1w2_v:.2f}" if isinstance(w1w2_v, float) and np.isfinite(w1w2_v) else "W1-W2=n/a"
    fig.suptitle(
        f"{summary.get('name')} ({summary.get('lens_source_id')}) | θ_AB={summary.get('sep_ab_arcsec', 0):.2f}\" | "
        f"{w_txt} | {summary.get('legacy_verdict')}",
        fontsize=10.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


class LegacySurveyDR10Client:
    """Synchronous HTTP client for world-public DESI Legacy Survey DR10 Tractor & FITS cutouts."""

    def __init__(
        self,
        base_url: str = LEGACY_VIEWER_BASE_URL,
        *,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": "gravlens-rubin-td/0.1.0"},
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> LegacySurveyDR10Client:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_bytes(self, url: str, *, max_retries: int = 3) -> bytes:
        for attempt in range(max_retries):
            try:
                resp = self._client.get(url)
                if resp.status_code == 404:
                    return b""
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.content
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt + 1 < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return b""
        return b""

    def fetch_tractor_box(
        self,
        ra_deg: float,
        dec_deg: float,
        *,
        half_size_arcsec: float = 8.0,
        layer: str = "ls-dr10",
        lens_source_id: int | None = None,
    ) -> pd.DataFrame:
        """Fetch Legacy Survey DR10 Tractor catalog sources inside a sky box around `(ra_deg, dec_deg)`."""
        ddec = half_size_arcsec / 3600.0
        dra = ddec / max(float(np.cos(np.deg2rad(dec_deg))), 0.1)
        url = (
            f"{self.base_url}/{layer}/cat.fits"
            f"?ralo={ra_deg - dra:.6f}&rahi={ra_deg + dra:.6f}"
            f"&declo={dec_deg - ddec:.6f}&dechi={dec_deg + ddec:.6f}"
        )
        raw = self._get_bytes(url)
        return parse_tractor_fits_bytes(raw, lens_source_id=lens_source_id)

    def fetch_cutout_fits(
        self,
        ra_deg: float,
        dec_deg: float,
        *,
        layer: str = "ls-dr10",
        pixscale_arcsec: float = 0.20,
        size_pix: int = 60,
    ) -> bytes:
        """Fetch calibrated multi-band FITS cutout bytes for `ls-dr10`, `ls-dr10-model`, or `ls-dr10-resid`."""
        url = (
            f"{self.base_url}/fits-cutout"
            f"?ra={ra_deg:.6f}&dec={dec_deg:.6f}"
            f"&layer={layer}&pixscale={pixscale_arcsec:.3f}&size={int(size_pix)}"
        )
        return self._get_bytes(url)
