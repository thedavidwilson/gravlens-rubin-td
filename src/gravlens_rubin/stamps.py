"""Rubin 30x30 FITS Science/Template/Difference stamp processing and Gaia-overlaid PNG rendering."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class StampTriplet:
    science: np.ndarray
    template: np.ndarray
    difference: np.ndarray
    pixel_scale_arcsec: float = 0.2


@dataclass(frozen=True)
class StampMetrics:
    peak_snr: float
    pos_flux_sum: float
    neg_flux_sum: float
    dipole_asymmetry: float
    peak_dx_arcsec: float
    peak_dy_arcsec: float
    peak_nearest_component: str
    peak_offset_from_component_arcsec: float


def load_fits_image(path_or_bytes: Path | bytes) -> np.ndarray:
    """Extract the primary 2D image array from a Rubin cutout FITS file or raw bytes."""
    source: Path | io.BytesIO = (
        io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else Path(path_or_bytes)
    )
    with fits.open(source, ignore_missing_simple=True) as hdul:
        for hdu in hdul:
            if hdu.data is not None and np.ndim(hdu.data) == 2:
                return np.asarray(hdu.data, dtype=np.float64)
    raise ValueError("No 2D image HDU found in FITS cutout.")


def load_stamp_triplet(
    science_fits: Path | bytes,
    template_fits: Path | bytes,
    difference_fits: Path | bytes,
    *,
    pixel_scale_arcsec: float = 0.2,
) -> StampTriplet:
    """Load Science, Template, and Difference FITS cutouts into a unified StampTriplet."""
    return StampTriplet(
        science=load_fits_image(science_fits),
        template=load_fits_image(template_fits),
        difference=load_fits_image(difference_fits),
        pixel_scale_arcsec=pixel_scale_arcsec,
    )


def _robust_mad_std(arr: np.ndarray) -> float:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 1.0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    return max(1.4826 * mad, 1e-6)


def compute_stamp_metrics(
    triplet: StampTriplet,
    *,
    component_offsets_arcsec: dict[str, tuple[float, float]] | None = None,
) -> StampMetrics:
    """Compute quantitative dipole, SNR, and component-alignment metrics on the difference stamp.

    `component_offsets_arcsec` maps component labels ('A', 'B', ...) to (delta_ra_star, delta_dec)
    in arcseconds relative to the stamp center (where +East is left, +North is up in standard FITS
    North-up/East-left orientation, i.e., dx_pix = -dra_star / scale, dy_pix = +ddec / scale).
    """
    diff = np.nan_to_num(triplet.difference, nan=0.0)
    ny, nx = diff.shape
    cy = 0.5 * (ny - 1)
    cx = 0.5 * (nx - 1)

    bg_std = _robust_mad_std(diff)
    abs_diff = np.abs(diff)
    py, px = np.unravel_index(int(np.argmax(abs_diff)), diff.shape)
    peak_val = float(diff[py, px])
    peak_snr = float(peak_val / bg_std)

    # Measure positive and negative flux within an 11x11 box (~2.2") around peak to capture both dipole lobes
    y0, y1 = max(0, py - 5), min(ny, py + 6)
    x0, x1 = max(0, px - 5), min(nx, px + 6)
    core = diff[y0:y1, x0:x1]
    pos_sum = float(np.sum(core[core > 2.0 * bg_std]))
    neg_sum = float(np.sum(np.abs(core[core < -2.0 * bg_std])))
    total_abs = pos_sum + neg_sum
    # 0 = pure symmetric dipole, 1 = pure single-sign monopole flicker
    dipole_asymmetry = float(abs(pos_sum - neg_sum) / total_abs) if total_abs > 0 else 0.0

    # Standard astronomical orientation: +East = -x_pixel, +North = +y_pixel
    peak_dra_star = -(px - cx) * triplet.pixel_scale_arcsec
    peak_ddec = (py - cy) * triplet.pixel_scale_arcsec

    nearest_label = "NONE"
    nearest_offset = float(np.hypot(peak_dra_star, peak_ddec))
    if component_offsets_arcsec:
        best_dist = float("inf")
        for label, (comp_dra, comp_ddec) in component_offsets_arcsec.items():
            dist = float(np.hypot(peak_dra_star - comp_dra, peak_ddec - comp_ddec))
            if dist < best_dist:
                best_dist = dist
                nearest_label = label
        nearest_offset = best_dist

    return StampMetrics(
        peak_snr=peak_snr,
        pos_flux_sum=pos_sum,
        neg_flux_sum=neg_sum,
        dipole_asymmetry=dipole_asymmetry,
        peak_dx_arcsec=float(peak_dra_star),
        peak_dy_arcsec=float(peak_ddec),
        peak_nearest_component=nearest_label,
        peak_offset_from_component_arcsec=float(nearest_offset),
    )


def _asinh_stretch(img: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    clean = np.nan_to_num(img, nan=float(np.nanmedian(img)) if np.any(np.isfinite(img)) else 0.0)
    lo, hi = np.percentile(clean, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(clean)
    scaled = np.clip((clean - lo) / (hi - lo), 0.0, 1.0)
    return np.arcsinh(5.0 * scaled) / np.arcsinh(5.0)


def render_stamp_triplet_png(
    triplet: StampTriplet,
    *,
    component_offsets_arcsec: dict[str, tuple[float, float]] | None = None,
    title: str = "Rubin 30x30 Cutout Triplet + Gaia DR4 GravLens Geometry",
    out_path: Path | None = None,
    p_low: float = 1.0,
    p_high: float = 99.5,
    dpi: int = 150,
) -> bytes:
    """Render Science / Template / Difference stamps overlaid with Gaia component crosshairs to PNG bytes."""
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.4), dpi=dpi)
    ny, nx = triplet.difference.shape
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    scale = triplet.pixel_scale_arcsec

    panels = [
        ("Science (asinh)", _asinh_stretch(triplet.science, p_low, p_high), "viridis", None, None),
        ("Template (asinh)", _asinh_stretch(triplet.template, p_low, p_high), "viridis", None, None),
    ]
    diff_clean = np.nan_to_num(triplet.difference, nan=0.0)
    vmax = max(float(np.percentile(np.abs(diff_clean), 99.5)), _robust_mad_std(diff_clean) * 3.0)
    panels.append(("Difference (signed)", diff_clean, "RdBu_r", -vmax, vmax))

    marker_colors = ["#00FFAA", "#FFD166", "#FF5D8F", "#72EFDD", "#F4A261", "#E9C46A"]

    for ax, (panel_title, data, cmap, vmin, vmax_p) in zip(axes, panels, strict=True):
        ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax_p, interpolation="nearest")
        ax.set_title(panel_title, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

        if component_offsets_arcsec:
            for idx, (label, (dra, ddec)) in enumerate(component_offsets_arcsec.items()):
                px = cx - dra / scale
                py = cy + ddec / scale
                color = marker_colors[idx % len(marker_colors)]
                ax.plot(px, py, marker="+", markersize=9, markeredgewidth=1.6, color=color)
                ax.text(
                    px + 1.1,
                    py + 1.1,
                    label,
                    color=color,
                    fontsize=8,
                    fontweight="bold",
                    bbox={"facecolor": "black", "alpha": 0.45, "pad": 0.8, "edgecolor": "none"},
                )

    # 1 arcsec scalebar on Science panel
    bar_len_px = 1.0 / scale
    axes[0].plot([2.0, 2.0 + bar_len_px], [2.2, 2.2], color="white", lw=2.0)
    axes[0].text(2.0 + 0.5 * bar_len_px, 3.2, '1.0"', color="white", fontsize=8, ha="center")
    axes[0].text(nx - 2.0, 2.2, "N↑ E←", color="white", fontsize=7.5, ha="right")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    png_bytes = buf.getvalue()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(png_bytes)

    return png_bytes


def synthesize_stamp_triplet_fits(
    out_dir: Path,
    *,
    stem: str = "synthetic_lens",
    component_offsets_arcsec: dict[str, tuple[float, float]] | None = None,
    flickering_component: str = "B",
    flicker_amplitude: float = 180.0,
    inject_dipole_artifact: bool = False,
    pixel_scale_arcsec: float = 0.2,
    size: int = 30,
    seed: int = 42,
) -> dict[str, Path]:
    """Create realistic synthetic 30x30 Rubin Science/Template/Difference FITS cutouts for testing."""
    rng = np.random.default_rng(seed)
    offsets = component_offsets_arcsec or {"A": (0.0, 0.0), "B": (0.8, 0.9)}
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = 0.5 * (size - 1), 0.5 * (size - 1)
    psf_sigma_px = 0.75 / (2.355 * pixel_scale_arcsec)  # ~0.75" Rubin median seeing

    def gaussian_psf(dra: float, ddec: float, amp: float) -> np.ndarray:
        x0 = cx - dra / pixel_scale_arcsec
        y0 = cy + ddec / pixel_scale_arcsec
        return amp * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / (psf_sigma_px**2))

    # Extended lensing host galaxy centered near midpoint + two lensed quasar images
    template = np.zeros((size, size), dtype=np.float32)
    template += gaussian_psf(0.25, 0.25, 75.0)  # lensing galaxy
    for idx, (_label, (dra, ddec)) in enumerate(offsets.items()):
        template += gaussian_psf(dra, ddec, 320.0 if idx == 0 else 210.0)

    science = template.copy()
    if inject_dipole_artifact:
        # Sub-pixel astrometric misregistration on brightest component -> symmetric dipole
        dra_a, ddec_a = offsets["A"]
        science += gaussian_psf(dra_a + 0.14, ddec_a, 320.0) - gaussian_psf(dra_a, ddec_a, 320.0)
    else:
        dra_f, ddec_f = offsets[flickering_component]
        science += gaussian_psf(dra_f, ddec_f, flicker_amplitude)

    noise_sci = rng.normal(0.0, 4.5, size=(size, size)).astype(np.float32)
    noise_tpl = rng.normal(0.0, 2.5, size=(size, size)).astype(np.float32)
    science_noisy = (science + noise_sci).astype(np.float32)
    template_noisy = (template + noise_tpl).astype(np.float32)
    diff_noisy = (science_noisy - template_noisy).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for kind, data in (("science", science_noisy), ("template", template_noisy), ("difference", diff_noisy)):
        path = out_dir / f"{stem}_{kind}.fits"
        hdu = fits.PrimaryHDU(data=data)
        hdu.header["PIXSCALE"] = (pixel_scale_arcsec, "arcsec/pixel")
        hdu.header["KIND"] = kind.upper()
        hdu.writeto(path, overwrite=True)
        paths[kind] = path

    return paths
