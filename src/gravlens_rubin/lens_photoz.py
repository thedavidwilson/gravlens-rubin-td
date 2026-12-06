"""DESI Legacy Survey DR10 red-sequence photometric redshift estimator for lensing galaxies.

Estimates deflector redshifts z_d +/- sigma_{z_d} from resolved DECam (g, r, i, z) and unWISE (W1)
photometry (or PSF-subtracted residual aperture colors) using an empirical passive early-type LRG
color-redshift track (anchored to Zhou et al. 2020/2023 DESI Legacy Survey LRG templates) combined
with a mild physical lensing-geometry prior 0.05 < z_d < z_source - 0.10.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Empirical passive early-type (LRG / 10-Gyr red-sequence) AB color-redshift track in DECam g,r,i,z + WISE W1.
# Columns: z, g-r, r-i, i-z, r-z, z-W1(AB)
_LRG_TRACK = np.array(
    [
        [0.10, 0.92, 0.40, 0.25, 0.65, 0.05],
        [0.15, 1.12, 0.43, 0.27, 0.70, 0.18],
        [0.20, 1.32, 0.46, 0.29, 0.75, 0.30],
        [0.25, 1.48, 0.50, 0.31, 0.81, 0.42],
        [0.30, 1.62, 0.55, 0.33, 0.88, 0.52],
        [0.35, 1.72, 0.62, 0.35, 0.97, 0.62],
        [0.40, 1.80, 0.70, 0.38, 1.08, 0.70],
        [0.45, 1.84, 0.78, 0.41, 1.19, 0.78],
        [0.50, 1.85, 0.87, 0.44, 1.31, 0.86],
        [0.55, 1.84, 0.96, 0.48, 1.44, 0.95],
        [0.60, 1.81, 1.04, 0.54, 1.58, 1.06],
        [0.65, 1.77, 1.12, 0.61, 1.73, 1.18],
        [0.70, 1.73, 1.18, 0.70, 1.88, 1.31],
        [0.75, 1.68, 1.24, 0.80, 2.04, 1.45],
        [0.80, 1.62, 1.28, 0.90, 2.18, 1.58],
        [0.85, 1.56, 1.30, 0.98, 2.28, 1.70],
        [0.90, 1.50, 1.31, 1.05, 2.36, 1.80],
        [0.95, 1.44, 1.31, 1.10, 2.41, 1.88],
        [1.00, 1.38, 1.30, 1.14, 2.44, 1.95],
        [1.05, 1.32, 1.28, 1.17, 2.45, 2.00],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class DeflectorPhotoZResult:
    """Photometric redshift posterior summary for a foreground strong-lensing galaxy."""

    z_lens_median: float
    z_lens_sigma: float
    z_lens_p16: float
    z_lens_p84: float
    n_colors_used: int
    used_colors: tuple[str, ...]
    quality_flag: str
    chi2_min: float


def _flux_to_color(f_blue: float | None, f_red: float | None) -> float | None:
    if f_blue is None or f_red is None:
        return None
    if not (np.isfinite(f_blue) and np.isfinite(f_red)) or f_blue <= 0.0 or f_red <= 0.0:
        return None
    return float(-2.5 * np.log10(f_blue / f_red))


def estimate_deflector_photo_z(
    *,
    flux_g: float | None = None,
    flux_r: float | None = None,
    flux_i: float | None = None,
    flux_z: float | None = None,
    flux_w1: float | None = None,
    z_source: float | None = None,
    is_residual_photometry: bool = False,
    color_sigma_mag: float | None = None,
) -> DeflectorPhotoZResult:
    """Estimate foreground lensing galaxy z_d +/- sigma_{z_d} from Legacy DR10 fluxes (nanomaggies).

    Handles both cleanly deblended Tractor DEV/SER/REX deflectors (`is_residual_photometry=False`)
    and blended PSF-subtracted residual apertures (`is_residual_photometry=True`), automatically
    inflating color uncertainties and using g-band non-detections (flux_g <= 0) as lower bounds
    on (g - r) when the 4000 A break shifts redward of g-band (z_d >= 0.35).
    """
    z_max = 1.05
    if z_source is not None and np.isfinite(z_source):
        z_max = min(z_max, max(0.20, float(z_source) - 0.10))
    z_grid = np.linspace(0.10, z_max, 191, dtype=np.float64)

    # Interpolate empirical LRG color tracks onto z_grid
    t_gr = np.interp(z_grid, _LRG_TRACK[:, 0], _LRG_TRACK[:, 1])
    t_ri = np.interp(z_grid, _LRG_TRACK[:, 0], _LRG_TRACK[:, 2])
    t_iz = np.interp(z_grid, _LRG_TRACK[:, 0], _LRG_TRACK[:, 3])
    t_rz = np.interp(z_grid, _LRG_TRACK[:, 0], _LRG_TRACK[:, 4])
    t_zw1 = np.interp(z_grid, _LRG_TRACK[:, 0], _LRG_TRACK[:, 5])

    base_sig = float(color_sigma_mag) if color_sigma_mag is not None else (0.32 if is_residual_photometry else 0.16)

    chi2 = np.zeros_like(z_grid)
    used_colors: list[str] = []

    c_gr = _flux_to_color(flux_g, flux_r)
    c_ri = _flux_to_color(flux_r, flux_i)
    c_iz = _flux_to_color(flux_i, flux_z)
    c_rz = _flux_to_color(flux_r, flux_z)
    c_zw1 = _flux_to_color(flux_z, flux_w1)

    if c_gr is not None:
        chi2 += ((c_gr - t_gr) / (base_sig * 1.25)) ** 2
        used_colors.append(f"g-r={c_gr:.2f}")
    elif flux_g is not None and flux_r is not None and np.isfinite(flux_g) and flux_g <= 0.0 and flux_r > 0.5:
        # g-dropout red galaxy implies g - r >= 1.45 (soft one-sided penalty below z ~ 0.35)
        chi2 += (np.maximum(1.45 - t_gr, 0.0) / 0.25) ** 2
        used_colors.append("g-drop")

    if c_ri is not None and c_iz is not None:
        chi2 += ((c_ri - t_ri) / base_sig) ** 2
        chi2 += ((c_iz - t_iz) / base_sig) ** 2
        used_colors.append(f"r-i={c_ri:.2f}")
        used_colors.append(f"i-z={c_iz:.2f}")
    elif c_rz is not None:
        chi2 += ((c_rz - t_rz) / (base_sig * 1.15)) ** 2
        used_colors.append(f"r-z={c_rz:.2f}")

    if c_zw1 is not None and not is_residual_photometry:
        chi2 += ((c_zw1 - t_zw1) / (base_sig * 1.35)) ** 2
        used_colors.append(f"z-W1={c_zw1:.2f}")

    # Mild lensing-optical-depth volume prior peaking near z_d ~ 0.45 * z_source (capped at 0.55)
    z_prior_peak = min(0.55, 0.45 * float(z_source)) if (z_source is not None and np.isfinite(z_source)) else 0.48
    z_prior_sig = 0.24
    log_prior = -0.5 * ((z_grid - z_prior_peak) / z_prior_sig) ** 2
    if z_source is not None and np.isfinite(z_source):
        # Smooth physical lensing efficiency taper D_ds / D_s -> 0 as z_d -> z_s
        log_prior += np.log(np.clip(1.0 - z_grid / float(z_source), 1e-3, 1.0))

    log_post = -0.5 * chi2 + log_prior
    log_post -= float(np.max(log_post))
    pdf = np.exp(np.clip(log_post, -500.0, 0.0))
    norm = float(np.trapezoid(pdf, z_grid))
    pdf = pdf / norm if norm > 0 else np.ones_like(z_grid) / float(np.ptp(z_grid))

    dx = np.gradient(z_grid)
    cdf = np.cumsum(pdf * dx)
    cdf /= cdf[-1]
    p16, p50, p84 = (float(v) for v in np.interp((0.16, 0.50, 0.84), cdf, z_grid))

    # Include realistic systematic red-sequence photo-z floor (0.045 for resolved DEV, 0.09 for residual-only)
    sys_floor = 0.09 if (is_residual_photometry or len(used_colors) <= 1) else 0.045
    stat_sig = 0.5 * (p84 - p16)
    z_sig = float(np.hypot(stat_sig, sys_floor))

    if not is_residual_photometry and len(used_colors) >= 3:
        quality = "RESOLVED_MULTI_BAND"
    elif len(used_colors) >= 1:
        quality = "RESIDUAL_RED_SEQUENCE"
    else:
        quality = "LENSING_PRIOR_ONLY"

    return DeflectorPhotoZResult(
        z_lens_median=p50,
        z_lens_sigma=z_sig,
        z_lens_p16=p16,
        z_lens_p84=p84,
        n_colors_used=len(used_colors),
        used_colors=tuple(used_colors),
        quality_flag=quality,
        chi2_min=float(np.min(chi2)),
    )
