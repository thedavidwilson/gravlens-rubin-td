"""Tests for tangent-plane centroid alignment and DCR diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gravlens_rubin.astrometry import (
    associate_alerts_to_components,
    compute_centroid_axis_alignment,
    compute_dcr_diagnostics,
    tangent_plane_offsets,
)


def test_tangent_plane_offsets_wrap_ra_zero() -> None:
    dra, ddec = tangent_plane_offsets(0.001, 0.0, 359.999, 0.0)
    assert float(dra) == pytest.approx(0.002 * 3600.0, abs=1e-4)
    assert float(ddec) == pytest.approx(0.0, abs=1e-6)


def test_centroid_axis_alignment_detects_two_image_flickering() -> None:
    rng = np.random.default_rng(7)
    ra_a, dec_a = 45.0, -28.0
    dra_b = 1.2  # Pure East, PA = 90 deg
    cos_dec = np.cos(np.deg2rad(dec_a))
    ra_b = ra_a + dra_b / (3600.0 * cos_dec)
    dec_b = dec_a

    n = 30
    choose_b = np.arange(n) % 2 == 1
    alerts = pd.DataFrame(
        {
            "midpointMjdTai": np.linspace(60900.0, 61050.0, n),
            "band": np.where(np.arange(n) % 3 == 0, "g", "r"),
            "ra": np.where(choose_b, ra_b, ra_a) + rng.normal(0.0, 0.03, n) / (3600.0 * cos_dec),
            "dec": np.where(choose_b, dec_b, dec_a) + rng.normal(0.0, 0.03, n) / 3600.0,
        }
    )
    comps = pd.DataFrame(
        [
            {"ra": ra_a, "dec": dec_a, "g_mag": 19.0, "g_flux": 300.0},
            {"ra": ra_b, "dec": dec_b, "g_mag": 19.5, "g_flux": 190.0},
        ]
    )

    assoc = associate_alerts_to_components(alerts, comps, match_radius_arcsec=0.35)
    assert (assoc["matched_component_label"] == "A").sum() == 15
    assert (assoc["matched_component_label"] == "B").sum() == 15

    res = compute_centroid_axis_alignment(
        assoc,
        lens_source_id=42,
        ra_a=ra_a,
        dec_a=dec_a,
        ra_b=ra_b,
        dec_b=dec_b,
        match_radius_arcsec=0.35,
    )
    assert res.pa_ab_deg == pytest.approx(90.0, abs=0.2)
    assert res.elongation_ratio > 5.0
    assert res.is_axis_aligned is True


def test_dcr_diagnostics_returns_per_band_metrics() -> None:
    ra_ref, dec_ref = 100.0, -35.0
    mjds = np.linspace(60920.05, 60920.30, 12)  # spans range of hour angles / airmasses
    alerts = pd.DataFrame(
        {
            "midpointMjdTai": mjds,
            "band": ["g"] * 6 + ["r"] * 6,
            "ra": np.full(12, ra_ref),
            "dec": np.full(12, dec_ref),
        }
    )
    dcr = compute_dcr_diagnostics(alerts, ra_ref_deg=ra_ref, dec_ref_deg=dec_ref, pa_ab_deg=45.0)
    assert {r.band for r in dcr} == {"g", "r"}
    assert all(r.mean_airmass >= 1.0 for r in dcr)
