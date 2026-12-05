"""Unit tests for Gaia DR4 epoch light-curve preparation and Legacy Survey DR10 audit tools."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gravlens_rubin.io_gaia import (
    GAIA_EPOCH_ZERO_MJD,
    build_gravlens_observations_batch_adql,
    prepare_gaia_epoch_lightcurve,
)
from gravlens_rubin.io_legacy import (
    WISE_W1W2_VEGA_OFFSET,
    nanomaggies_to_ab_mag,
    summarize_legacy_system,
)
from gravlens_rubin.physics_plots import compute_shifted_overlap_and_corr


def test_prepare_gaia_epoch_lightcurve_sign_and_variability_metrics() -> None:
    sql = build_gravlens_observations_batch_adql([1001, 1002])
    assert "gaiadr4.grav_lens_observation" in sql
    assert "IN (1001, 1002)" in sql
    assert "ORDER BY" not in sql

    # Suppose brighter Component A has larger source_id (1067) than Component B (1065) -> sign = -1
    components_df = pd.DataFrame(
        [
            {
                "lens_source_id": 1000,
                "source_id": 1065,
                "component_id": 1,
                "n_obs": 30,
                "ra": 50.0,
                "dec": -30.0,
                "g_mag": 20.1,
                "g_flux": 150.0,
            },
            {
                "lens_source_id": 1000,
                "source_id": 1067,
                "component_id": 2,
                "n_obs": 32,
                "ra": 50.0004,
                "dec": -30.0003,
                "g_mag": 19.4,
                "g_flux": 280.0,
            },
        ]
    )
    epochs = np.linspace(1800.0, 3400.0, 20)
    signal = 1.0 + 0.12 * np.sin(epochs / 180.0)
    obs_a = pd.DataFrame(
        {
            "lens_source_id": 1000,
            "source_id": 1067,
            "component_id": 2,
            "observation_id": np.arange(20),
            "epoch": epochs,
            "g_flux": 280.0 * signal,
            "g_flux_error": np.full(20, 4.0),
        }
    )
    obs_b = pd.DataFrame(
        {
            "lens_source_id": 1000,
            "source_id": 1065,
            "component_id": 1,
            "observation_id": np.arange(20),
            "epoch": epochs + 45.0,
            "g_flux": 150.0 * signal,
            "g_flux_error": np.full(20, 3.0),
        }
    )
    obs_df = pd.concat([obs_a, obs_b], ignore_index=True)

    lc_df, meta = prepare_gaia_epoch_lightcurve(obs_df, components_df, 1000)
    assert len(lc_df) == 40
    assert meta["ab_to_id12_sign"] == -1
    assert float(lc_df["mjd"].min()) == pytest.approx(1800.0 + GAIA_EPOCH_ZERO_MJD)
    # Identical fractional modulation -> dlogvar ~ 0, minvar > 0.05
    assert float(meta["dlogvar"]) < 0.02
    assert float(meta["minvar"]) > 0.07

    overlap_d, corr_r = compute_shifted_overlap_and_corr(lc_df, delay_ab_days=45.0)
    assert overlap_d == pytest.approx(1600.0, rel=1e-3)
    assert corr_r > 0.99


def test_legacy_dr10_wise_agn_and_intervening_deflector() -> None:
    mag, err, snr = nanomaggies_to_ab_mag(100.0, mw_transmission=1.0, flux_ivar=1.0)
    assert mag == pytest.approx(17.5, abs=1e-4)
    assert snr == pytest.approx(100.0, rel=1e-4)
    assert err == pytest.approx(2.5 / np.log(10.0) / 100.0, rel=1e-4)
    assert WISE_W1W2_VEGA_OFFSET == pytest.approx(0.640, abs=1e-3)

    # Synthetic lens system: two blue PSF quasar images + intervening red DEV lensing galaxy
    ra_a, dec_a = 61.7926, -50.1002
    ra_b, dec_b = 61.7931, -50.1007
    tractor = pd.DataFrame(
        [
            {
                "ra": ra_a,
                "dec": dec_a,
                "type": "PSF",
                "shape_r": 0.0,
                "flux_g": 12.0,
                "flux_r": 15.0,
                "flux_i": 18.0,
                "flux_z": 20.0,
                "flux_w1": 120.0,
                "flux_w2": 235.0,
                "flux_ivar_g": 50.0,
                "flux_ivar_r": 50.0,
                "flux_ivar_i": 40.0,
                "flux_ivar_z": 30.0,
                "flux_ivar_w1": 2.0,
                "flux_ivar_w2": 1.0,
                "mw_transmission_g": 1.0,
                "mw_transmission_r": 1.0,
                "mw_transmission_i": 1.0,
                "mw_transmission_z": 1.0,
                "mw_transmission_w1": 1.0,
                "mw_transmission_w2": 1.0,
            },
            {
                "ra": ra_b,
                "dec": dec_b,
                "type": "PSF",
                "shape_r": 0.0,
                "flux_g": 7.0,
                "flux_r": 8.8,
                "flux_i": 10.5,
                "flux_z": 11.8,
                "flux_w1": 70.0,
                "flux_w2": 130.0,
                "flux_ivar_g": 50.0,
                "flux_ivar_r": 50.0,
                "flux_ivar_i": 40.0,
                "flux_ivar_z": 30.0,
                "flux_ivar_w1": 2.0,
                "flux_ivar_w2": 1.0,
                "mw_transmission_g": 1.0,
                "mw_transmission_r": 1.0,
                "mw_transmission_i": 1.0,
                "mw_transmission_z": 1.0,
                "mw_transmission_w1": 1.0,
                "mw_transmission_w2": 1.0,
            },
            {
                "ra": 0.5 * (ra_a + ra_b),
                "dec": 0.5 * (dec_a + dec_b),
                "type": "DEV",
                "shape_r": 0.85,
                "flux_g": 0.3,
                "flux_r": 1.8,
                "flux_i": 4.2,
                "flux_z": 6.5,
                "flux_w1": 25.0,
                "flux_w2": 18.0,
                "flux_ivar_g": 50.0,
                "flux_ivar_r": 50.0,
                "flux_ivar_i": 40.0,
                "flux_ivar_z": 30.0,
                "flux_ivar_w1": 2.0,
                "flux_ivar_w2": 1.0,
                "mw_transmission_g": 1.0,
                "mw_transmission_r": 1.0,
                "mw_transmission_i": 1.0,
                "mw_transmission_z": 1.0,
                "mw_transmission_w1": 1.0,
                "mw_transmission_w2": 1.0,
            },
        ]
    )
    summary = summarize_legacy_system(
        tractor,
        lens_source_id=4830236636170244480,
        name="DES J0407-5006",
        ra_a=ra_a,
        dec_a=dec_a,
        ra_b=ra_b,
        dec_b=dec_b,
    )
    assert summary["has_third_inter_source"] is True
    assert summary["third_source_type"] == "DEV"
    assert summary["is_wise_agn"] is True
    assert float(summary["w1_minus_w2_vega"]) > 1.2
    assert summary["legacy_verdict"] == "INTERVENING_DEFLECTOR_COMPONENT"


def test_legacy_dr10_flags_qso_galaxy_projection() -> None:
    ra_a, dec_a = 10.0, -44.0
    ra_b, dec_b = 10.0004, -44.0004
    tractor = pd.DataFrame(
        [
            {
                "ra": ra_a,
                "dec": dec_a,
                "type": "REX",
                "shape_r": 0.25,
                "flux_g": 6.0,
                "flux_r": 8.0,
                "flux_i": 9.5,
                "flux_z": 10.5,
                "flux_w1": 15.0,
                "flux_w2": 14.0,
                "flux_ivar_g": 40.0,
                "flux_ivar_r": 40.0,
                "flux_ivar_i": 40.0,
                "flux_ivar_z": 30.0,
                "flux_ivar_w1": 2.0,
                "flux_ivar_w2": 2.0,
                "mw_transmission_g": 1.0,
                "mw_transmission_r": 1.0,
                "mw_transmission_i": 1.0,
                "mw_transmission_z": 1.0,
                "mw_transmission_w1": 1.0,
                "mw_transmission_w2": 1.0,
            },
            {
                "ra": ra_b,
                "dec": dec_b,
                "type": "SER",
                "shape_r": 1.15,
                "flux_g": 12.0,
                "flux_r": 38.0,
                "flux_i": 58.0,
                "flux_z": 75.0,
                "flux_w1": 85.0,
                "flux_w2": 72.0,
                "flux_ivar_g": 40.0,
                "flux_ivar_r": 40.0,
                "flux_ivar_i": 40.0,
                "flux_ivar_z": 30.0,
                "flux_ivar_w1": 2.0,
                "flux_ivar_w2": 2.0,
                "mw_transmission_g": 1.0,
                "mw_transmission_r": 1.0,
                "mw_transmission_i": 1.0,
                "mw_transmission_z": 1.0,
                "mw_transmission_w1": 1.0,
                "mw_transmission_w2": 1.0,
            },
        ]
    )
    summary = summarize_legacy_system(
        tractor,
        lens_source_id=9999,
        name="J0040-4400",
        ra_a=ra_a,
        dec_a=dec_a,
        ra_b=ra_b,
        dec_b=dec_b,
    )
    assert summary["legacy_verdict"] == "QSO_GALAXY_PAIR_PROJECTION"
    assert float(summary["delta_g_minus_r"]) > 0.8
