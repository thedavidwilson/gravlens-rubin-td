"""Space-ground astrometric centroid-shift tests and Differential Chromatic Refraction (DCR) diagnostics.

Combines Gaia DR4 GravLens component geometry (arXiv:2612.05683v1) with Rubin LSST
difference-image centroids and Cerro Pachon airmass/parallactic geometry (arXiv:2611.07161v1).
"""

from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time


@dataclass(frozen=True)
class CentroidAlignmentResult:
    lens_source_id: int
    n_epochs: int
    sep_ab_arcsec: float
    pa_ab_deg: float
    sigma_parallel_arcsec: float
    sigma_perp_arcsec: float
    elongation_ratio: float
    mean_parallel_offset_arcsec: float
    fraction_near_a: float
    fraction_near_b: float
    is_axis_aligned: bool


@dataclass(frozen=True)
class DCRBandResult:
    band: str
    n_epochs: int
    mean_airmass: float
    slope_arcsec_per_tanz: float
    intercept_arcsec: float
    r_squared: float
    mean_cos_pa_zenith: float


def tangent_plane_offsets(
    ra_deg: np.ndarray | float,
    dec_deg: np.ndarray | float,
    ra0_deg: float,
    dec0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project sky coordinates onto a local tangent plane centered at (ra0_deg, dec0_deg).

    Returns (delta_ra_star_arcsec, delta_dec_arcsec) where +delta_ra_star is East and +delta_dec is North.
    """
    ra_arr = np.asarray(ra_deg, dtype=float)
    dec_arr = np.asarray(dec_deg, dtype=float)
    cos_dec0 = np.cos(np.deg2rad(dec0_deg))
    # Wrap RA differences cleanly across 0/360 deg boundary
    dra_wrapped = ((ra_arr - ra0_deg + 180.0) % 360.0) - 180.0
    dra_star_arcsec = dra_wrapped * cos_dec0 * 3600.0
    ddec_arcsec = (dec_arr - dec0_deg) * 3600.0
    return dra_star_arcsec, ddec_arcsec


def associate_alerts_to_components(
    alerts_df: pd.DataFrame,
    components_df: pd.DataFrame,
    *,
    match_radius_arcsec: float = 0.45,
) -> pd.DataFrame:
    """Match each Rubin alert centroid to its nearest Gaia DR4 GravLens component."""
    if alerts_df.empty or components_df.empty:
        out = alerts_df.copy()
        out["matched_component_label"] = pd.Series(dtype="object")
        out["matched_component_offset_arcsec"] = pd.Series(dtype=float)
        return out

    ordered_comps = components_df.sort_values(
        by=["g_mag", "g_flux"], ascending=[True, False], na_position="last"
    ).reset_index(drop=True)
    labels = [chr(ord("A") + idx) for idx in range(len(ordered_comps))]

    ra0 = float(ordered_comps.iloc[0]["ra"])
    dec0 = float(ordered_comps.iloc[0]["dec"])
    comp_x, comp_y = tangent_plane_offsets(
        ordered_comps["ra"].to_numpy(dtype=float),
        ordered_comps["dec"].to_numpy(dtype=float),
        ra0,
        dec0,
    )
    alert_x, alert_y = tangent_plane_offsets(
        alerts_df["ra"].to_numpy(dtype=float),
        alerts_df["dec"].to_numpy(dtype=float),
        ra0,
        dec0,
    )

    dx = alert_x[:, None] - comp_x[None, :]
    dy = alert_y[:, None] - comp_y[None, :]
    dists = np.hypot(dx, dy)

    nearest_idx = np.argmin(dists, axis=1)
    nearest_dist = dists[np.arange(len(alerts_df)), nearest_idx]

    matched_labels = [
        labels[idx] if dist <= match_radius_arcsec else "UNMATCHED"
        for idx, dist in zip(nearest_idx, nearest_dist, strict=True)
    ]

    out = alerts_df.copy()
    out["dra_from_a_arcsec"] = alert_x
    out["ddec_from_a_arcsec"] = alert_y
    out["matched_component_label"] = matched_labels
    out["matched_component_offset_arcsec"] = nearest_dist
    return out


def compute_centroid_axis_alignment(
    alerts_df: pd.DataFrame,
    *,
    lens_source_id: int,
    ra_a: float,
    dec_a: float,
    ra_b: float,
    dec_b: float,
    match_radius_arcsec: float = 0.45,
    min_epochs: int = 6,
) -> CentroidAlignmentResult:
    """Test whether Rubin difference-image centroids wander preferentially along the Gaia A-B axis."""
    dra_ab, ddec_ab = tangent_plane_offsets(ra_b, dec_b, ra_a, dec_a)
    sep_ab = float(np.hypot(dra_ab, ddec_ab))
    pa_ab_deg = float(np.rad2deg(np.arctan2(dra_ab, ddec_ab)) % 360.0)

    if alerts_df.empty or sep_ab <= 0:
        return CentroidAlignmentResult(
            lens_source_id=lens_source_id,
            n_epochs=0,
            sep_ab_arcsec=sep_ab,
            pa_ab_deg=pa_ab_deg,
            sigma_parallel_arcsec=np.nan,
            sigma_perp_arcsec=np.nan,
            elongation_ratio=np.nan,
            mean_parallel_offset_arcsec=np.nan,
            fraction_near_a=0.0,
            fraction_near_b=0.0,
            is_axis_aligned=False,
        )

    ux = float(dra_ab / sep_ab)
    uy = float(ddec_ab / sep_ab)
    # Perpendicular unit vector rotated 90 deg clockwise on the tangent plane
    vx = uy
    vy = -ux

    ax, ay = tangent_plane_offsets(
        alerts_df["ra"].to_numpy(dtype=float),
        alerts_df["dec"].to_numpy(dtype=float),
        ra_a,
        dec_a,
    )
    proj_parallel = ax * ux + ay * uy
    proj_perp = ax * vx + ay * vy

    ddof = 1 if len(alerts_df) > 1 else 0
    sigma_par = float(np.std(proj_parallel, ddof=ddof))
    sigma_perp = float(np.std(proj_perp, ddof=ddof))
    elongation = float(sigma_par / max(sigma_perp, 1e-4))

    dist_a = np.hypot(ax, ay)
    dist_b = np.hypot(ax - float(dra_ab), ay - float(ddec_ab))
    frac_a = float(np.mean(dist_a <= match_radius_arcsec))
    frac_b = float(np.mean(dist_b <= match_radius_arcsec))

    # Aligned flickering exhibits clear elongation along A-B and detections near B (not solely A)
    is_aligned = (
        len(alerts_df) >= min_epochs
        and elongation >= 1.5
        and frac_b >= 0.10
    )

    return CentroidAlignmentResult(
        lens_source_id=lens_source_id,
        n_epochs=int(len(alerts_df)),
        sep_ab_arcsec=sep_ab,
        pa_ab_deg=pa_ab_deg,
        sigma_parallel_arcsec=sigma_par,
        sigma_perp_arcsec=sigma_perp,
        elongation_ratio=elongation,
        mean_parallel_offset_arcsec=float(np.mean(proj_parallel)),
        fraction_near_a=frac_a,
        fraction_near_b=frac_b,
        is_axis_aligned=bool(is_aligned),
    )


def compute_parallactic_and_airmass(
    ra_deg: float,
    dec_deg: float,
    mjd_tai: np.ndarray,
    *,
    site_lat_deg: float = -30.244633,
    site_lon_deg: float = -70.749417,
    site_elevation_m: float = 2663.0,
) -> pd.DataFrame:
    """Compute zenith distance, airmass, and parallactic angle at Vera C. Rubin Observatory."""
    mjd_arr = np.asarray(mjd_tai, dtype=float)
    location = EarthLocation(
        lat=site_lat_deg * u.deg,
        lon=site_lon_deg * u.deg,
        height=site_elevation_m * u.m,
    )
    times = Time(mjd_arr, format="mjd", scale="tai", location=location)
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    altaz = coord.transform_to(AltAz(obstime=times, location=location))

    alt_rad = altaz.alt.to_value(u.rad)
    zenith_rad = np.clip(0.5 * np.pi - alt_rad, 0.0, np.deg2rad(89.0))
    airmass = 1.0 / np.clip(np.cos(zenith_rad), 0.05, 1.0)
    tan_z = np.tan(zenith_rad)

    # Local sidereal hour angle H = LST - RA
    lst_deg = times.sidereal_time("apparent").to_value(u.deg)
    ha_rad = np.deg2rad((lst_deg - ra_deg + 180.0) % 360.0 - 180.0)
    lat_rad = np.deg2rad(site_lat_deg)
    dec_rad = np.deg2rad(dec_deg)

    # Parallactic angle q (angle from North through East toward the Zenith)
    parallactic_rad = np.arctan2(
        np.sin(ha_rad),
        np.tan(lat_rad) * np.cos(dec_rad) - np.sin(dec_rad) * np.cos(ha_rad),
    )

    return pd.DataFrame(
        {
            "midpointMjdTai": mjd_arr,
            "zenith_deg": np.rad2deg(zenith_rad),
            "airmass": airmass,
            "tan_z": tan_z,
            "parallactic_angle_deg": np.rad2deg(parallactic_rad),
        }
    )


def compute_dcr_diagnostics(
    alerts_df: pd.DataFrame,
    *,
    ra_ref_deg: float,
    dec_ref_deg: float,
    pa_ab_deg: float | None = None,
    site_lat_deg: float = -30.244633,
    site_lon_deg: float = -70.749417,
    site_elevation_m: float = 2663.0,
) -> list[DCRBandResult]:
    """Fit zenith-projected astrometric shifts vs. tan(z) per band to quantify DCR (arXiv:2611.07161v1)."""
    if alerts_df.empty or "midpointMjdTai" not in alerts_df.columns:
        return []

    geom = compute_parallactic_and_airmass(
        ra_ref_deg,
        dec_ref_deg,
        alerts_df["midpointMjdTai"].to_numpy(dtype=float),
        site_lat_deg=site_lat_deg,
        site_lon_deg=site_lon_deg,
        site_elevation_m=site_elevation_m,
    )
    dra_star, ddec = tangent_plane_offsets(
        alerts_df["ra"].to_numpy(dtype=float),
        alerts_df["dec"].to_numpy(dtype=float),
        ra_ref_deg,
        dec_ref_deg,
    )

    q_rad = np.deg2rad(geom["parallactic_angle_deg"].to_numpy(dtype=float))
    # Zenith unit vector on tangent plane (East, North) = (sin q, cos q)
    proj_zenith = dra_star * np.sin(q_rad) + ddec * np.cos(q_rad)

    work = alerts_df[["band"]].copy().reset_index(drop=True)
    work["tan_z"] = geom["tan_z"].to_numpy()
    work["airmass"] = geom["airmass"].to_numpy()
    work["proj_zenith"] = proj_zenith
    work["q_rad"] = q_rad

    pa_rad = np.deg2rad(pa_ab_deg) if pa_ab_deg is not None else None
    results: list[DCRBandResult] = []
    for band, grp in work.groupby("band", sort=True):
        if len(grp) < 3:
            continue
        x = grp["tan_z"].to_numpy(dtype=float)
        y = grp["proj_zenith"].to_numpy(dtype=float)
        if np.std(x) < 1e-4:
            slope, intercept, r2 = 0.0, float(np.mean(y)), 0.0
        else:
            slope, intercept = np.polyfit(x, y, 1)
            y_pred = slope * x + intercept
            ss_res = float(np.sum((y - y_pred) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        mean_cos = (
            float(np.mean(np.abs(np.cos(grp["q_rad"].to_numpy(dtype=float) - pa_rad))))
            if pa_rad is not None
            else np.nan
        )
        results.append(
            DCRBandResult(
                band=str(band),
                n_epochs=int(len(grp)),
                mean_airmass=float(grp["airmass"].mean()),
                slope_arcsec_per_tanz=float(slope),
                intercept_arcsec=float(intercept),
                r_squared=r2,
                mean_cos_pa_zenith=mean_cos,
            )
        )

    return results
