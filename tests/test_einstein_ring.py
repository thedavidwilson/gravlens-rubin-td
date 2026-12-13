"""Offline unit tests for pixel-level HST Einstein-ring EPL+Shear modeling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from gravlens_rubin.einstein_ring import (
    _build_moffat_psf_kernel,
    _sersic_host_profile,
    fit_hst_einstein_ring,
)
from gravlens_rubin.hst_astrometry import moffat2d
from gravlens_rubin.lens_mass import epl_shear_deflection_and_potential


def test_moffat_psf_kernel_normalized_and_symmetric() -> None:
    kern = _build_moffat_psf_kernel(alpha_pix=2.0, beta=2.5, half_size=8)
    assert kern.shape == (17, 17)
    assert abs(float(np.sum(kern)) - 1.0) < 1e-12
    assert np.allclose(kern, kern.T)


def test_fit_hst_einstein_ring_recovers_synthetic_ring_and_parities(tmp_path: Path) -> None:
    """Forward-simulate a 2-image lensed quasar + Sersic Einstein ring FITS cutout and verify recovery."""
    ny, nx = 91, 91
    pixscale = 0.05  # 0.05"/pix (ACS/WFC)
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra0, dec0 = 76.1600, -24.7750
    cosd = float(np.cos(np.deg2rad(dec0)))

    # True deflector at (0, 0) arcsec, images at (+1.1, 0) and (-0.75, 0)
    px_arc = (xx - 45.0) * pixscale
    py_arc = (yy - 45.0) * pixscale
    ax, ay, _ = epl_shear_deflection_and_potential(
        px_arc, py_arc, theta_e_arcsec=0.95, axis_ratio_q=0.78, pa_deg_eon=30.0, gamma_slope=2.0
    )
    host = 15.0 * _sersic_host_profile(px_arc - ax, py_arc - ay, 0.12, 0.02, 0.14, 0.85, 0.0)

    # Two QSO PSFs + central deflector + sky noise
    rng = np.random.default_rng(42)
    qso_a = moffat2d(xx, yy, 45.0 + 1.10 / pixscale, 45.0, 250.0, 1.8, 2.5)
    qso_b = moffat2d(xx, yy, 45.0 - 0.75 / pixscale, 45.0, 140.0, 1.8, 2.5)
    gal = 40.0 * np.exp(-0.5 * ((xx - 45.0) ** 2 + (yy - 45.0) ** 2) / (3.0**2))
    img = qso_a + qso_b + gal + host + rng.normal(0.0, 0.08, size=(ny, nx))

    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = 46.0
    hdr["CRPIX2"] = 46.0
    hdr["CRVAL1"] = ra0
    hdr["CRVAL2"] = dec0
    hdr["CD1_1"] = pixscale / 3600.0
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = pixscale / 3600.0
    hdr["INSTRUME"] = "ACS"
    hdr["FILTER1"] = "F814W"
    fpath = tmp_path / "synth_ring.fits"
    fits.PrimaryHDU(data=img.astype(np.float32), header=hdr).writeto(fpath)

    comps = pd.DataFrame(
        [
            {"lens_source_id": 1, "ra": ra0 + 1.10 / (3600.0 * cosd), "dec": dec0, "g_flux": 250.0},
            {"lens_source_id": 1, "ra": ra0 - 0.75 / (3600.0 * cosd), "dec": dec0, "g_flux": 140.0},
        ]
    )
    res = fit_hst_einstein_ring(fpath, comps, lens_source_id=1, label="SYNTH_RING")
    assert res.parities == ("MINIMUM", "SADDLE")
    assert res.ring_snr > 10.0
    assert 0.75 < res.theta_e_arcsec < 1.15
    assert res.delta_fermat_ab_arcsec2 > 0.0
