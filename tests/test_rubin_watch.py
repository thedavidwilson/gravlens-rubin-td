"""Unit tests for incremental Rubin LSST watchlist monitoring and digest generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from gravlens_rubin.model_router import ModelRouter, ModelRouterConfig
from gravlens_rubin.rubin_watch import (
    compute_watch_statuses,
    load_watch_state,
    render_watch_digest_markdown,
    save_watch_state,
    synthesize_routine_brief,
)


def test_watch_status_deltas_state_persistence_and_low_tier_digest(tmp_path: Path) -> None:
    wl = pd.DataFrame(
        [
            {
                "lens_source_id": 1001,
                "name": "DR4Gaia_A",
                "label": "Lens A",
                "category": "PUBLISHED_COSMO",
                "priority": 1,
                "ra_deg": 61.79,
                "dec_deg": -50.10,
                "sep_ab_arcsec": 1.72,
                "baseline_delta_bic": 20.0,
                "baseline_delay_ab_days": 120.0,
            },
            {
                "lens_source_id": 1002,
                "name": "DR4Gaia_B",
                "label": "Dossier B",
                "category": "FOLLOWUP_DOSSIER",
                "priority": 1,
                "ra_deg": 89.40,
                "dec_deg": -29.99,
                "sep_ab_arcsec": 0.80,
                "baseline_delta_bic": 19.1,
                "baseline_delay_ab_days": 82.2,
            },
        ]
    )
    src = pd.DataFrame(
        [
            {"lens_source_id": 1001, "diaSourceId": 1, "midpointMjdTai": 61100.2, "band": "r"},
            {"lens_source_id": 1001, "diaSourceId": 2, "midpointMjdTai": 61105.4, "band": "i"},
            {"lens_source_id": 1001, "diaSourceId": 3, "midpointMjdTai": 61112.1, "band": "r"},
        ]
    )
    fp = pd.DataFrame(
        [
            {"lens_source_id": 1001, "forcedSourceOnDiaObjectId": 10, "midpointMjdTai": 61114.0, "band": "g"},
            {"lens_source_id": 1001, "forcedSourceOnDiaObjectId": 11, "midpointMjdTai": 61115.0, "band": "r"},
        ]
    )
    prev_state = {"1001": {"n_dia_sources": 1, "n_fp_rows": 0, "max_mjd": 61090.0}}
    refits = {1001: {"best_model": "M1_STATIC_DRW", "best_delta_bic": 26.5, "best_delay_ab_days": 122.4}}

    statuses = compute_watch_statuses(wl, src, fp, prev_state, refit_by_id=refits)
    assert len(statuses) == 2

    s_a, s_b = statuses[0], statuses[1]
    assert s_a.has_new_data is True
    assert s_a.delta_dia_sources == 2
    assert s_a.delta_fp_rows == 2
    assert s_a.status_flag == "NEW_EPOCHS_BIC_GAIN"
    assert s_b.has_new_data is False
    assert s_b.status_flag == "AWAITING_FIRST_RUBIN_ALERT"

    state_file = tmp_path / "watch_state.json"
    save_watch_state(state_file, statuses, polled_utc="2026-12-06 00:00 UTC")
    reloaded = load_watch_state(state_file)
    assert reloaded["1001"]["n_dia_sources"] == 3
    assert reloaded["1001"]["last_delta_bic"] == 26.5

    router = ModelRouter(ModelRouterConfig())
    brief, route = synthesize_routine_brief(statuses, router=router, live_gemini=False)
    assert route.tier == "low"
    assert route.model == "gemini-3.5-flash-lite"

    md = render_watch_digest_markdown(statuses, brief_md=brief, route=route, polled_utc="2026-12-06 00:00 UTC")
    assert "Lens A" in md
    assert "NEW_EPOCHS_BIC_GAIN" in md
    assert "Dossier B" in md
