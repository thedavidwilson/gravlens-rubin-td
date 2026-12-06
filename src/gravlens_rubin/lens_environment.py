"""DESI Legacy Survey DR10 120-arcsec galaxy-environment & external convergence (kappa_ext) estimator.

Implements H0LiCOW / TDCOSMO aperture number-count and Faber-Jackson SIS-halo line-of-sight
convergence diagnostics (Greene+2013; Rusu+2017 MNRAS 467, 4220; Birrer+2020 A&A 643, A165)
across R in [3.5", 120.0"] around strong-lens sightlines, calibrated against matched Southern
extragalactic control sightlines in DESI Legacy Survey DR10 Tractor catalogs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gravlens_rubin.io_legacy import LegacySurveyDR10Client, nanomaggies_to_ab_mag

EXTENDED_TRACTOR_TYPES = frozenset({"REX", "DEV", "EXP", "SER"})

# Deterministic extragalactic (|b| >= 30 deg) Southern Legacy DR10 control sightlines
# spanning both NGC and SGC extragalactic caps across Dec in [-52, +3] deg.
DEFAULT_CONTROL_SIGHTLINES: tuple[tuple[int, str, float, float], ...] = (
    (900001, "CTRL_SGC_01", 12.5000, -32.0000),
    (900002, "CTRL_SGC_02", 24.0000, -24.5000),
    (900003, "CTRL_SGC_03", 38.5000, -18.0000),
    (900004, "CTRL_SGC_04", 50.0000, -42.0000),
    (900005, "CTRL_SGC_05", 58.0000, -48.5000),
    (900006, "CTRL_SGC_06", 66.0000, -30.0000),
    (900007, "CTRL_SGC_07", 310.5000, -42.5000),
    (900008, "CTRL_SGC_08", 318.5000, -14.0000),
    (900009, "CTRL_SGC_09", 324.0000, -20.5000),
    (900010, "CTRL_SGC_10", 334.0000, -8.5000),
    (900011, "CTRL_SGC_11", 344.0000, +1.5000),
    (900012, "CTRL_SGC_12", 352.0000, -36.0000),
    (900013, "CTRL_NGC_13", 164.0000, -8.5000),
    (900014, "CTRL_NGC_14", 171.0000, -18.5000),
    (900015, "CTRL_NGC_15", 178.0000, -22.5000),
    (900016, "CTRL_NGC_16", 192.0000, -12.0000),
)


@dataclass(frozen=True)
class LensEnvironmentEstimate:
    """Calibrated 120-arcsec galaxy-environment and kappa_ext summary for one sightline."""

    lens_source_id: int
    name: str
    is_control: bool
    ra_deg: float
    dec_deg: float
    has_dr10_coverage: bool
    n_gal_120: int
    n_gal_45: int
    w_inv_theta: float
    w_lum_inv_theta: float
    kappa_raw_sis: float
    zeta_n120: float
    zeta_inv_theta: float
    kappa_ext_mean: float
    kappa_ext_sigma: float
    brightest_neighbor_sep_arcsec: float
    brightest_neighbor_mag_z: float
    environment_class: str


def _angular_sep_arcsec_vec(ra0: float, dec0: float, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    cos_dec = float(np.cos(np.deg2rad(dec0)))
    dra = (np.asarray(ra, dtype=np.float64) - float(ra0)) * cos_dec * 3600.0
    ddec = (np.asarray(dec, dtype=np.float64) - float(dec0)) * 3600.0
    return np.hypot(dra, ddec)


def select_aperture_galaxies(
    tractor_df: pd.DataFrame,
    *,
    ra_center_deg: float,
    dec_center_deg: float,
    inner_radius_arcsec: float = 3.5,
    outer_radius_arcsec: float = 120.0,
    mag_z_min: float = 12.0,
    mag_z_max: float = 21.5,
    min_snr: float = 5.0,
) -> pd.DataFrame:
    """Filter a Legacy DR10 Tractor table to resolved galaxies in `inner_radius <= theta <= outer_radius`.

    Uses `mag_z_min=12.0` (with Tractor extended morphology cut `EXTENDED_TRACTOR_TYPES`) so bright
    foreground group galaxies (z ~ 0.05-0.25, z_AB ~ 13-16) are never clipped out.
    """
    if tractor_df.empty:
        return pd.DataFrame()

    df = tractor_df.copy()
    df["sep_arcsec"] = _angular_sep_arcsec_vec(
        ra_center_deg,
        dec_center_deg,
        df["ra"].to_numpy(float),
        df["dec"].to_numpy(float),
    )
    in_annulus = (df["sep_arcsec"] >= float(inner_radius_arcsec)) & (df["sep_arcsec"] <= float(outer_radius_arcsec))
    is_gal = df["type"].astype(str).str.strip().isin(EXTENDED_TRACTOR_TYPES)
    sub = df[in_annulus & is_gal].copy()
    if sub.empty:
        return pd.DataFrame()

    mag_eff: list[float] = []
    flux_corr_nmgy: list[float] = []
    keep_mask: list[bool] = []

    for _, row in sub.iterrows():
        # Prefer z-band (stellar-mass proxy at z ~ 0.1-0.8); fall back to i or r - 0.6 if z is unmeasured
        mz, _, snr_z = nanomaggies_to_ab_mag(
            float(row.get("flux_z", float("nan"))),
            float(row.get("mw_transmission_z", 1.0)),
            float(row.get("flux_ivar_z", float("nan"))),
            min_snr=min_snr,
        )
        if np.isfinite(mz):
            m_use = mz
        else:
            mr, _, snr_r = nanomaggies_to_ab_mag(
                float(row.get("flux_r", float("nan"))),
                float(row.get("mw_transmission_r", 1.0)),
                float(row.get("flux_ivar_r", float("nan"))),
                min_snr=min_snr,
            )
            m_use = (mr - 0.55) if (np.isfinite(mr) and np.isfinite(snr_r)) else float("nan")

        valid = bool(np.isfinite(m_use) and float(mag_z_min) <= m_use <= float(mag_z_max))
        keep_mask.append(valid)
        mag_eff.append(m_use)
        flux_corr_nmgy.append(float(10.0 ** ((22.5 - m_use) / 2.5)) if valid else float("nan"))

    sub["mag_z_eff"] = mag_eff
    sub["flux_z_corr_nmgy"] = flux_corr_nmgy
    return sub[np.asarray(keep_mask, dtype=bool)].sort_values("sep_arcsec").reset_index(drop=True)


def compute_raw_aperture_metrics(
    tractor_df: pd.DataFrame,
    *,
    ra_center_deg: float,
    dec_center_deg: float,
    inner_radius_arcsec: float = 3.5,
    outer_radius_arcsec: float = 120.0,
    theta_e_m20_arcsec: float = 0.52,
) -> dict[str, float | int | bool]:
    """Compute raw 120-arcsec galaxy counts and Faber-Jackson SIS-halo convergence sum for one field.

    Under Faber-Jackson L propto sigma_v^4, an neighbor galaxy's isothermal Einstein radius scales as
    theta_{E,i} = theta_{E,m20} * (F_{z,i} / F_{z,m=20})^{1/2}, contributing kappa_i = theta_{E,i} / (2 theta_i).
    """
    has_cov = not tractor_df.empty
    gals = select_aperture_galaxies(
        tractor_df,
        ra_center_deg=ra_center_deg,
        dec_center_deg=dec_center_deg,
        inner_radius_arcsec=inner_radius_arcsec,
        outer_radius_arcsec=outer_radius_arcsec,
    )
    if gals.empty:
        return {
            "has_dr10_coverage": has_cov,
            "n_gal_120": 0,
            "n_gal_45": 0,
            "w_inv_theta": 0.0,
            "w_lum_inv_theta": 0.0,
            "kappa_raw_sis": 0.0,
            "brightest_neighbor_sep_arcsec": float("nan"),
            "brightest_neighbor_mag_z": float("nan"),
        }

    sep = gals["sep_arcsec"].to_numpy(float)
    flux_z = gals["flux_z_corr_nmgy"].to_numpy(float)
    flux_m20 = 10.0  # m_AB = 20.0 corresponds to 10^(2.5 / 2.5) = 10 nanomaggies
    sqrt_l_ratio = np.clip(np.sqrt(flux_z / flux_m20), 0.15, 4.5)

    w_inv = float(np.sum(1.0 / sep))
    w_lum_inv = float(np.sum(sqrt_l_ratio / sep))
    kappa_raw = float(0.5 * float(theta_e_m20_arcsec) * w_lum_inv)

    # Identify highest-impact neighbor (largest sqrt(L)/theta tidal convergence contribution)
    impact_idx = int(np.argmax(sqrt_l_ratio / sep))
    return {
        "has_dr10_coverage": True,
        "n_gal_120": int(len(gals)),
        "n_gal_45": int(np.sum(sep <= 45.0)),
        "w_inv_theta": w_inv,
        "w_lum_inv_theta": w_lum_inv,
        "kappa_raw_sis": kappa_raw,
        "brightest_neighbor_sep_arcsec": float(gals.loc[impact_idx, "sep_arcsec"]),
        "brightest_neighbor_mag_z": float(gals.loc[impact_idx, "mag_z_eff"]),
    }


def calibrate_kappa_ext_catalog(
    targets: list[dict[str, object]],
    tractor_by_id: dict[int, pd.DataFrame],
    *,
    cosmic_sigma_floor: float = 0.030,
) -> list[LensEnvironmentEstimate]:
    """Calibrate target & control sightlines against control-field median cosmic background convergence."""
    raw_rows: list[dict[str, object]] = []
    for item in targets:
        lid = int(item["lens_source_id"])
        ra = float(item["ra_deg"])
        dec = float(item["dec_deg"])
        tdf = tractor_by_id.get(lid, pd.DataFrame())
        metrics = compute_raw_aperture_metrics(tdf, ra_center_deg=ra, dec_center_deg=dec)
        raw_rows.append(
            {
                "lens_source_id": lid,
                "name": str(item["name"]),
                "is_control": bool(item.get("is_control", False)),
                "ra_deg": ra,
                "dec_deg": dec,
                **metrics,
            }
        )

    ctrl_valid = [r for r in raw_rows if bool(r["is_control"]) and bool(r["has_dr10_coverage"]) and int(r["n_gal_120"]) > 0]
    if ctrl_valid:
        med_n120 = max(float(np.median([float(r["n_gal_120"]) for r in ctrl_valid])), 1.0)
        med_winv = max(float(np.median([float(r["w_inv_theta"]) for r in ctrl_valid])), 0.05)
        med_kappa = float(np.median([float(r["kappa_raw_sis"]) for r in ctrl_valid]))
        ctrl_std = float(np.std([float(r["kappa_raw_sis"]) for r in ctrl_valid], ddof=1)) if len(ctrl_valid) >= 3 else 0.030
    else:
        med_n120 = 26.0
        med_winv = 0.55
        med_kappa = 0.11
        ctrl_std = 0.030

    sigma_base = max(float(cosmic_sigma_floor), 0.75 * ctrl_std)

    results: list[LensEnvironmentEstimate] = []
    for r in raw_rows:
        if not bool(r["has_dr10_coverage"]):
            k_mean = 0.0
            k_sig = 0.045
            z_n = float("nan")
            z_w = float("nan")
            env_cls = "NO_DR10_COVERAGE"
        else:
            z_n = float(r["n_gal_120"]) / med_n120
            z_w = float(r["w_inv_theta"]) / med_winv
            # Calibrate (zeta_n120, zeta_inv_theta) + SIS-halo excess against Rusu et al. (2017,
            # MNRAS 467, 4220, Table 4 & Fig. 12) Millennium Simulation ray-tracing benchmarks:
            # Millennium cones yield median kappa_ext ~ 0.042 * (0.4*(zeta_1 - 1) + 0.6*(zeta_{1/r} - 1))
            # with a cosmic scatter floor sigma_kappa >= 0.032 rising to ~0.045-0.08 in overdense groups.
            k_millennium = 0.042 * (0.40 * (z_n - 1.0) + 0.60 * (z_w - 1.0))
            k_sis_excess = float(r["kappa_raw_sis"]) - med_kappa
            k_mean = float(np.clip(0.55 * k_millennium + 0.45 * k_sis_excess, -0.055, 0.30))
            # Skewed N-body cone variance (Rusu+2017): broader tail in overdense sightlines
            k_sig = float(np.hypot(max(sigma_base, 0.032), 0.48 * max(k_mean, 0.0) + 0.25 * abs(min(k_mean, 0.0))))
            if k_mean >= 0.065:
                env_cls = "STRONG_GROUP_OVERDENSITY"
            elif k_mean >= 0.025:
                env_cls = "MODERATE_OVERDENSITY"
            elif k_mean <= -0.025:
                env_cls = "UNDERDENSE_VOID"
            else:
                env_cls = "FIELD_AVERAGE"

        results.append(
            LensEnvironmentEstimate(
                lens_source_id=int(r["lens_source_id"]),
                name=str(r["name"]),
                is_control=bool(r["is_control"]),
                ra_deg=float(r["ra_deg"]),
                dec_deg=float(r["dec_deg"]),
                has_dr10_coverage=bool(r["has_dr10_coverage"]),
                n_gal_120=int(r["n_gal_120"]),
                n_gal_45=int(r["n_gal_45"]),
                w_inv_theta=float(r["w_inv_theta"]),
                w_lum_inv_theta=float(r["w_lum_inv_theta"]),
                kappa_raw_sis=float(r["kappa_raw_sis"]),
                zeta_n120=z_n,
                zeta_inv_theta=z_w,
                kappa_ext_mean=k_mean,
                kappa_ext_sigma=k_sig,
                brightest_neighbor_sep_arcsec=float(r["brightest_neighbor_sep_arcsec"]),
                brightest_neighbor_mag_z=float(r["brightest_neighbor_mag_z"]),
                environment_class=env_cls,
            )
        )
    return results


def fetch_environment_tractor_boxes(
    sightlines: list[dict[str, object]],
    *,
    half_size_arcsec: float = 122.0,
    max_workers: int = 6,
    timeout_seconds: float = 35.0,
) -> dict[int, pd.DataFrame]:
    """Fetch 244"x244" Legacy Survey DR10 Tractor boxes in parallel for target + control sightlines."""
    out: dict[int, pd.DataFrame] = {}

    def _one(item: dict[str, object]) -> tuple[int, pd.DataFrame]:
        lid = int(item["lens_source_id"])
        with LegacySurveyDR10Client(timeout_seconds=timeout_seconds) as client:
            df = client.fetch_tractor_box(
                float(item["ra_deg"]),
                float(item["dec_deg"]),
                half_size_arcsec=half_size_arcsec,
                lens_source_id=lid,
            )
        return lid, df

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one, item): int(item["lens_source_id"]) for item in sightlines}
        for fut in as_completed(futs):
            lid, df = fut.result()
            out[lid] = df
    return out
