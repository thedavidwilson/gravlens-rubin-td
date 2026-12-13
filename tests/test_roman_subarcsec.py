"""Offline regression tests for gravlens_rubin.io_roman sub-arcsecond lensing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gravlens_rubin.io_roman import (
    detect_red_deflector_between_images,
    find_subarcsec_lens_multiplets,
)


def test_find_subarcsec_lens_multiplets_selects_achromatic_compact_pair() -> None:
    df = pd.DataFrame(
        {
            "ra": [
                150.000000,
                150.000000 + (0.45 / 3600.0),  # 0.45" achromatic lens pair
                150.010000,
                150.010000 + (0.50 / 3600.0),  # 0.50" mismatched-color pair (star + galaxy)
                150.020000,
                150.020000 + (1.50 / 3600.0),  # 1.50" too wide for sub-arcsec filter
            ],
            "dec": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "f106_mag": [21.5, 22.1, 21.0, 21.0, 21.0, 21.2],
            "f158_mag": [21.0, 21.5, 20.5, 19.2, 20.5, 20.7],
        }
    )
    hits = find_subarcsec_lens_multiplets(df, min_sep_arcsec=0.15, max_sep_arcsec=0.85)
    assert len(hits) == 1
    assert hits.iloc[0]["idx_a"] == 0
    assert hits.iloc[0]["idx_b"] == 1
    assert 0.44 <= hits.iloc[0]["sep_arcsec"] <= 0.46


def test_detect_red_deflector_between_images_positive_and_null() -> None:
    rng = np.random.default_rng(42)
    ny, nx = 41, 41
    yy, xx = np.mgrid[0:ny, 0:nx]
    pos_a = (17.0, 20.0)
    pos_b = (23.0, 20.0)  # 6 pix = 0.66" separation at 0.11"/pix

    base_red = rng.normal(0.0, 1.0, size=(ny, nx))
    base_blue = rng.normal(0.0, 1.0, size=(ny, nx))

    # Null control: no galaxy between images
    null_res = detect_red_deflector_between_images(base_red, base_blue, pos_a, pos_b)
    assert null_res.deflector_detected is False

    # Inject red deflector galaxy at midpoint (20, 20)
    galaxy = np.exp(-0.5 * (((xx - 20.0) ** 2 + (yy - 20.0) ** 2) / 1.2**2))
    with_lens_red = base_red + 18.0 * galaxy
    with_lens_blue = base_blue + 2.0 * galaxy
    pos_res = detect_red_deflector_between_images(with_lens_red, with_lens_blue, pos_a, pos_b)
    assert pos_res.deflector_detected is True
    assert pos_res.snr_red >= 5.0
    assert pos_res.red_minus_blue_excess > 0.0
