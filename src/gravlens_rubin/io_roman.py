"""Roman WFI (0.11"/pix NIR) sub-arcsecond strong-lens & red-deflector add-on.

Supports:
1. Bandwidth-smart S3 discovery on ``s3://stpubdata/roman/public/`` (AWS Open Data free egress),
   ``_wcs.asdf`` footprint checks, and ``L4/*_cat.parquet`` cone searches.
2. Sub-arcsecond (0.15"-0.85") lens multiplet screening in Roman L4 NIR catalogs—the regime
   blended by ground-based Rubin/DECam seeing (~0.8"-1.0").
3. Red deflector-galaxy residual detection between lensed quasar images in F158/F184 vs. F106
   postage stamps (catching z > 1 deflectors missed by optical Gaia/Euclid VIS imaging).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
import httpx
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

S3_HTTP_BASE = "https://stpubdata.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
ROMAN_WFI_PIXSCALE_ARCSEC = 0.11


@dataclass(frozen=True)
class RomanS3Product:
    key: str
    size_bytes: int

    @property
    def https_url(self) -> str:
        return f"{S3_HTTP_BASE}/{self.key}"


@dataclass(frozen=True)
class DeflectorCheckResult:
    """Result of testing for a red lensing galaxy between two resolved quasar images."""

    mid_flux_red: float
    mid_flux_blue: float
    snr_red: float
    red_minus_blue_excess: float
    deflector_detected: bool


def list_s3_prefixes(prefix: str = "roman/public/", timeout: float = 15.0) -> list[str]:
    """List immediate sub-prefixes under ``s3://stpubdata/<prefix>``."""
    resp = httpx.get(
        S3_HTTP_BASE,
        params={"list-type": "2", "prefix": prefix, "delimiter": "/"},
        timeout=timeout,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    return [el.text for el in root.findall(".//s3:CommonPrefixes/s3:Prefix", S3_NS) if el.text]


def list_s3_objects(
    prefix: str,
    max_keys: int = 50,
    suffix: str | None = None,
    timeout: float = 15.0,
) -> list[RomanS3Product]:
    """List objects under ``s3://stpubdata/<prefix>`` without downloading payloads."""
    resp = httpx.get(
        S3_HTTP_BASE,
        params={"list-type": "2", "prefix": prefix, "max-keys": str(max_keys)},
        timeout=timeout,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    items: list[RomanS3Product] = []
    for node in root.findall(".//s3:Contents", S3_NS):
        key_el = node.find("s3:Key", S3_NS)
        size_el = node.find("s3:Size", S3_NS)
        if key_el is None or key_el.text is None or size_el is None or size_el.text is None:
            continue
        size_bytes = int(size_el.text)
        if size_bytes == 0:
            continue
        if suffix and not key_el.text.endswith(suffix):
            continue
        items.append(RomanS3Product(key=key_el.text, size_bytes=size_bytes))
    return items


def check_target_in_roman_wcs(
    wcs_asdf_path: Path, ra_deg: float, dec_deg: float
) -> tuple[bool, float, float]:
    """Check whether (ra_deg, dec_deg) falls inside a Roman ``_wcs.asdf`` footprint."""
    import roman_datamodels as rdm

    with rdm.open(wcs_asdf_path) as dm:
        if hasattr(dm, "wcs_l2"):
            wcs = dm.wcs_l2
        elif hasattr(dm.meta, "wcs"):
            wcs = dm.meta.wcs
        else:
            raise AttributeError(f"Could not locate WCS on Roman model {type(dm)}")
        x_pix, y_pix = wcs.world_to_pixel_values(ra_deg, dec_deg)
        nx, ny = 4088, 4088
        if hasattr(dm, "data"):
            ny, nx = dm.data.shape[-2:]
        inside = (0.0 <= float(x_pix) < nx) and (0.0 <= float(y_pix) < ny)
        return inside, float(x_pix), float(y_pix)


def find_subarcsec_lens_multiplets(
    catalog_df: pd.DataFrame,
    *,
    min_sep_arcsec: float = 0.15,
    max_sep_arcsec: float = 0.85,
    max_color_diff_mag: float = 0.45,
    ra_col: str = "ra",
    dec_col: str = "dec",
    mag_blue_col: str = "f106_mag",
    mag_red_col: str = "f158_mag",
) -> pd.DataFrame:
    """Identify compact sub-arcsecond (0.15"-0.85") achromatic lens pair candidates in Roman L4 data."""
    required = {ra_col, dec_col}
    if not required.issubset(catalog_df.columns):
        raise KeyError(f"Missing required coordinate columns: {sorted(required - set(catalog_df.columns))}")
    if len(catalog_df) < 2:
        return pd.DataFrame(
            columns=["idx_a", "idx_b", "ra_mid", "dec_mid", "sep_arcsec", "delta_color_mag"]
        )

    coords = SkyCoord(
        ra=catalog_df[ra_col].to_numpy(dtype=float) * u.deg,
        dec=catalog_df[dec_col].to_numpy(dtype=float) * u.deg,
        frame="icrs",
    )
    i1, i2, sep2d, _ = coords.search_around_sky(coords, max_sep_arcsec * u.arcsec)
    sep_as = sep2d.arcsec
    keep = (i1 < i2) & (sep_as >= min_sep_arcsec) & (sep_as <= max_sep_arcsec)

    has_colors = mag_blue_col in catalog_df.columns and mag_red_col in catalog_df.columns
    if has_colors:
        colors = (
            catalog_df[mag_blue_col].to_numpy(dtype=float)
            - catalog_df[mag_red_col].to_numpy(dtype=float)
        )
    else:
        colors = np.full(len(catalog_df), np.nan, dtype=float)

    rows: list[dict[str, Any]] = []
    for a, b, sep in zip(i1[keep], i2[keep], sep_as[keep], strict=True):
        dcol = float(abs(colors[a] - colors[b])) if has_colors else float("nan")
        if has_colors and np.isfinite(dcol) and dcol > max_color_diff_mag:
            continue
        rows.append(
            {
                "idx_a": int(a),
                "idx_b": int(b),
                "ra_mid": float(0.5 * (coords[a].ra.deg + coords[b].ra.deg)),
                "dec_mid": float(0.5 * (coords[a].dec.deg + coords[b].dec.deg)),
                "sep_arcsec": float(sep),
                "delta_color_mag": dcol,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["idx_a", "idx_b", "ra_mid", "dec_mid", "sep_arcsec", "delta_color_mag"]
        )
    return pd.DataFrame(rows).sort_values("sep_arcsec").reset_index(drop=True)


def detect_red_deflector_between_images(
    stamp_red: np.ndarray,
    stamp_blue: np.ndarray,
    pos_a_xy: tuple[float, float],
    pos_b_xy: tuple[float, float],
    *,
    aperture_radius_pix: float = 1.5,
    snr_threshold: float = 5.0,
) -> DeflectorCheckResult:
    """Measure midpoint residual flux in red (F158/F184) vs. blue (F106) stamps.

    Computes background MAD in an outer annulus (excluding image A/B positions) and checks
    whether a significant red deflector galaxy sits between the two quasar images.
    """
    red = np.asarray(stamp_red, dtype=float)
    blue = np.asarray(stamp_blue, dtype=float)
    if red.shape != blue.shape or red.ndim != 2:
        raise ValueError("stamp_red and stamp_blue must be 2D arrays of identical shape.")

    ny, nx = red.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    mx = 0.5 * (pos_a_xy[0] + pos_b_xy[0])
    my = 0.5 * (pos_a_xy[1] + pos_b_xy[1])

    r_mid = np.hypot(xx - mx, yy - my)
    r_a = np.hypot(xx - pos_a_xy[0], yy - pos_a_xy[1])
    r_b = np.hypot(xx - pos_b_xy[0], yy - pos_b_xy[1])

    mid_mask = (r_mid <= aperture_radius_pix) & (r_a > 1.5) & (r_b > 1.5)
    bg_mask = (r_mid >= max(8.0, 2.0 * aperture_radius_pix)) & (r_a >= 5.0) & (r_b >= 5.0)

    if not np.any(mid_mask) or np.sum(bg_mask) < 10:
        return DeflectorCheckResult(
            mid_flux_red=float("nan"),
            mid_flux_blue=float("nan"),
            snr_red=float("nan"),
            red_minus_blue_excess=float("nan"),
            deflector_detected=False,
        )

    bg_red = red[bg_mask]
    bg_blue = blue[bg_mask]
    med_red = float(np.nanmedian(bg_red))
    med_blue = float(np.nanmedian(bg_blue))
    sigma_red = float(1.4826 * np.nanmedian(np.abs(bg_red - med_red)))

    n_mid = int(np.sum(mid_mask))
    flux_red = float(np.nansum(red[mid_mask] - med_red))
    flux_blue = float(np.nansum(blue[mid_mask] - med_blue))

    if sigma_red <= 0.0 or not np.isfinite(sigma_red):
        snr_red = float("nan")
    else:
        snr_red = flux_red / (sigma_red * np.sqrt(n_mid))

    excess = flux_red - flux_blue
    detected = bool(np.isfinite(snr_red) and snr_red >= snr_threshold and excess > 0.0)
    return DeflectorCheckResult(
        mid_flux_red=flux_red,
        mid_flux_blue=flux_blue,
        snr_red=float(snr_red),
        red_minus_blue_excess=float(excess),
        deflector_detected=detected,
    )
