"""Tests for the JAX + tinygp multi-band DRW time-delay inference engine."""

from __future__ import annotations

import pandas as pd
import pytest

from gravlens_rubin.drw_model import (
    clean_and_bin_lightcurve,
    fit_blended_echo_drw,
    fit_resolved_multiband_drw,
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
    assert 0.45 < res.flux_ratio < 0.95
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
