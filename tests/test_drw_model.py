"""Tests for the JAX + tinygp multi-band DRW time-delay inference engine."""

from __future__ import annotations

import pandas as pd
import pytest

from gravlens_rubin.drw_model import (
    clean_and_bin_lightcurve,
    fit_blended_echo_drw,
    fit_microlensed_multiband_drw,
    fit_resolved_multiband_drw,
    predict_microlensing_component,
    simulate_lensed_multiband_lightcurve,
)


def test_resolved_multiband_drw_recovers_injected_time_delay() -> None:
    true_delay = 32.0
    resolved_lc, _ = simulate_lensed_multiband_lightcurve(
        true_delay_days=true_delay,
        tau_days=100.0,
        flux_ratio=0.70,
        bands=("g", "r", "i"),
        n_epochs_per_band=45,
        baseline_days=400.0,
        noise_fraction=0.07,
        microlensing_slope=0.12,
        seed=101,
    )
    res = fit_resolved_multiband_drw(
        resolved_lc,
        delay_min_days=-70.0,
        delay_max_days=70.0,
        delay_grid_steps=141,
        initial_flux_ratio=0.70,
    )
    assert res.mode == "resolved_pair"
    assert abs(res.delay_days - true_delay) < 4.0
    assert res.delta_bic > 15.0
    # In magnitude (log-flux) space, intrinsic AGN variability amplitude ratio across A & B is ~1.0
    assert 0.75 < res.flux_ratio < 1.25
    assert res.is_interior_optimum is True
    assert res.hit_delay_bound is False
    assert res.hit_tau_bound is False
    assert res.hit_flux_ratio_bound is False


def test_blended_echo_drw_recovers_delay_with_gaia_flux_ratio() -> None:
    true_delay = 40.0
    _, blended_lc = simulate_lensed_multiband_lightcurve(
        true_delay_days=true_delay,
        tau_days=80.0,
        flux_ratio=0.75,
        bands=("g", "r"),
        n_epochs_per_band=60,
        baseline_days=450.0,
        noise_fraction=0.05,
        microlensing_slope=0.0,
        seed=202,
    )
    res = fit_blended_echo_drw(
        blended_lc,
        gaia_flux_ratio=0.75,
        delay_min_days=15.0,
        delay_max_days=70.0,
        delay_grid_steps=111,
    )
    assert res.mode == "blended_echo"
    assert abs(res.delay_days - true_delay) < 6.0
    assert res.delta_log_likelihood > 2.0
    assert res.is_interior_optimum is True


def test_clean_and_bin_lightcurve_clips_glitches_and_bins_nights() -> None:
    df = pd.DataFrame(
        [
            {"mjd": 61090.10, "band": "i", "flux": 68000.0, "flux_err": 300.0},
            {"mjd": 61090.12, "band": "i", "flux": 68400.0, "flux_err": 300.0},
            {"mjd": 61091.15, "band": "i", "flux": 67500.0, "flux_err": 320.0},
            {"mjd": 61092.20, "band": "i", "flux": 69100.0, "flux_err": 310.0},
            {"mjd": 61093.10, "band": "i", "flux": 66900.0, "flux_err": 305.0},
            {"mjd": 61094.10, "band": "i", "flux": -275650.0, "flux_err": 185000.0},  # catastrophic glitch
            {"mjd": 61095.10, "band": "i", "flux": 68200.0, "flux_err": 300.0},
        ]
    )
    cleaned = clean_and_bin_lightcurve(df, mad_sigma=5.0, bin_width_days=0.5)
    # Two same-night 61090.10/61090.12 points merge into 1, and -275650 glitch is dropped -> 5 nightly epochs
    assert len(cleaned) == 5
    assert cleaned["flux"].min() > 60000.0
    assert cleaned.iloc[0]["flux"] == pytest.approx(68200.0, abs=1.0)
    assert cleaned.iloc[0]["flux_err"] == pytest.approx(300.0 / (2.0**0.5), rel=1e-3)


def test_microlensed_multiband_drw_recovers_caustic_modulated_12yr_delay() -> None:
    import numpy as np

    true_delay = 58.0
    # Gaia era (MJD ~ 57000-58500 in e-/s) + Rubin era (MJD ~ 61200-61380 in nJy)
    gaia_lc, _ = simulate_lensed_multiband_lightcurve(
        true_delay_days=true_delay,
        tau_days=90.0,
        flux_ratio=0.65,
        bands=("G",),
        n_epochs_per_band=55,
        baseline_days=1400.0,
        noise_fraction=0.04,
        microlensing_slope=0.0,
        seed=303,
    )
    gaia_lc["mjd"] = gaia_lc["mjd"] - 3900.0  # shift to MJD ~ 57000
    gaia_lc["band"] = "Gaia_G"

    # Inject a strong nonlinear Gaussian caustic crossing on Component B in Gaia era
    b_mask = gaia_lc["component"] == "B"
    t_b = gaia_lc.loc[b_mask, "mjd"].to_numpy(float)
    caustic_flux = 160.0 * np.exp(-0.5 * ((t_b - 57950.0) / 180.0) ** 2)
    gaia_lc.loc[b_mask, "flux"] = gaia_lc.loc[b_mask, "flux"].to_numpy(float) + caustic_flux

    rubin_lc, _ = simulate_lensed_multiband_lightcurve(
        true_delay_days=true_delay,
        tau_days=90.0,
        flux_ratio=0.65,
        bands=("g", "i"),
        n_epochs_per_band=18,
        baseline_days=180.0,
        noise_fraction=0.05,
        microlensing_slope=0.0,
        seed=404,
    )
    rubin_lc["band"] = "LSST_" + rubin_lc["band"]
    rubin_lc["flux"] = rubin_lc["flux"] * 25.0  # heterogeneous nJy scale (~25,000 nJy)
    rubin_lc["flux_err"] = rubin_lc["flux_err"] * 25.0

    joint_lc = pd.concat([gaia_lc, rubin_lc], ignore_index=True)

    static_res = fit_resolved_multiband_drw(
        joint_lc, delay_min_days=-150.0, delay_max_days=150.0, delay_grid_steps=151, initial_flux_ratio=0.65
    )
    micro_res = fit_microlensed_multiband_drw(
        joint_lc, delay_min_days=-150.0, delay_max_days=150.0, delay_grid_steps=151, initial_flux_ratio=0.65
    )

    assert abs(micro_res.delay_days - true_delay) < 6.0
    assert micro_res.delta_bic > static_res.delta_bic + 15.0
    assert micro_res.delta_bic > 10.0
    assert micro_res.sigma_micro > 0.2

    t_eval, m_mean, m_std = predict_microlensing_component(joint_lc, micro_res, target_band="Gaia_G")
    assert len(t_eval) == int(b_mask.sum())
    assert np.all(np.isfinite(m_mean)) and np.all(m_std >= 0.0)
