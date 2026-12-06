"""Tests for Gaia DR4 GravLens TAP and Fink/Pitt-Google Rubin client modules."""

from __future__ import annotations

import pandas as pd
import pytest

from gravlens_rubin.config import GaiaConfig, load_config
from gravlens_rubin.io_gaia import (
    RUBIN_DDF_FIELDS,
    SOUTHERN_EXTRAGALACTIC_SECTORS,
    build_compact_double_gravlens_adql,
    build_gdr3_astrometry_boxes_adql,
    build_gravlens_adql,
    build_gravlens_redshifts_adql,
    build_multiplet_summary,
    build_quad_gravlens_adql,
    build_single_quasar_control_adql,
    build_single_quasar_summary,
    evaluate_zero_pm_gate,
)
from gravlens_rubin.io_rubin import build_pitt_google_xmatch_sql, normalize_fink_columns


def test_load_config_reads_yaml(tmp_path) -> None:
    cfg = load_config("configs/pipeline.yaml", load_env=False)
    assert cfg.project.name == "gravlens-rubin-td"
    assert cfg.gemini.embedding_model == "gemini-embedding-2"
    assert cfg.gemini.decision_model == "gemini-decision-1"
    assert cfg.gaia.dec_max_deg == 15.0


def test_build_gravlens_adql_targets_verified_dr4_tables() -> None:
    sql = build_gravlens_adql(
        GaiaConfig(query_limit=250, dec_max_deg=10.0),
        fields=RUBIN_DDF_FIELDS,
        min_hesiod_score=0.5,
    )
    assert "gaiadr4.grav_lens_component" in sql
    assert "hesiod_score_mean" in sql
    assert "TOP 250" in sql
    assert "ORDER BY" not in sql

    z_sql = build_gravlens_redshifts_adql([101, 202])
    assert "gaiadr4.grav_lens_redshift" in z_sql


def test_build_multiplet_summary_geometry_and_flux_ratio() -> None:
    # Component A at (120.0, -30.0); Component B 1.0" East and 1.0" North -> sep=sqrt(2), PA=45 deg
    cos_dec = 0.8660254037844387
    df = pd.DataFrame(
        [
            {
                "lens_source_id": 1001,
                "source_id": 1,
                "name": "J0800-3000",
                "n_components": 2,
                "component_id": 0,
                "ra": 120.0,
                "dec": -30.0,
                "g_mag": 19.2,
                "g_flux": 400.0,
                "hesiod_score_mean": 0.91,
                "is_quasar": True,
                "redshift_qsoc": 1.62,
            },
            {
                "lens_source_id": 1001,
                "source_id": 2,
                "name": "J0800-3000",
                "n_components": 2,
                "component_id": 1,
                "ra": 120.0 + 1.0 / (3600.0 * cos_dec),
                "dec": -30.0 + 1.0 / 3600.0,
                "g_mag": 19.95,
                "g_flux": 200.0,
                "hesiod_score_mean": 0.88,
                "is_quasar": True,
                "redshift_qsoc": 1.62,
            },
        ]
    )
    summary = build_multiplet_summary(df)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["sep_ab_arcsec"] == pytest.approx(2.0**0.5, rel=1e-3)
    assert row["pa_ab_deg"] == pytest.approx(45.0, abs=0.1)
    assert row["flux_ratio_ba"] == pytest.approx(0.5, rel=1e-4)
    assert bool(row["any_is_quasar"]) is True


def test_normalize_fink_columns_and_bq_sql() -> None:
    raw = pd.DataFrame({"r:diaObjectId": [123], "r:psfFlux": [45.0], "v:separation_degree": [0.0002]})
    norm = normalize_fink_columns(raw)
    assert {"diaObjectId", "psfFlux", "separation_degree"} <= set(norm.columns)

    sql = build_pitt_google_xmatch_sql("my-proj.ds.multiplets")
    assert "pitt-alert-broker.lsst.alerts_v11_1" in sql
    assert "ST_DWITHIN" in sql


def test_transit_split_and_bprp_color_filter() -> None:
    df = pd.DataFrame(
        [
            # Multiplet 2001: genuine pair with matching BP/RP + one spurious <300mas n_obs=3 split
            {
                "lens_source_id": 2001,
                "source_id": 1,
                "name": "J1000-2000",
                "n_components": 3,
                "component_id": 1,
                "n_obs": 40,
                "ra": 150.0,
                "dec": -20.0,
                "g_mag": 19.0,
                "g_flux": 300.0,
                "bp_flux": 120.0,
                "rp_flux": 140.0,
                "is_quasar": True,
            },
            {
                "lens_source_id": 2001,
                "source_id": 2,
                "name": "J1000-2000",
                "n_components": 3,
                "component_id": 2,
                "n_obs": 3,  # <11 transits & 0.15" from comp 1 -> transit split
                "ra": 150.0,
                "dec": -20.0 + 0.15 / 3600.0,
                "g_mag": 19.1,
                "g_flux": 280.0,
                "bp_flux": 110.0,
                "rp_flux": 130.0,
                "is_quasar": False,
            },
            {
                "lens_source_id": 2001,
                "source_id": 3,
                "name": "J1000-2000",
                "n_components": 3,
                "component_id": 3,
                "n_obs": 35,
                "ra": 150.0,
                "dec": -20.0 + 1.5 / 3600.0,
                "g_mag": 19.5,
                "g_flux": 200.0,
                "bp_flux": 80.0,
                "rp_flux": 95.0,
                "is_quasar": True,
            },
        ]
    )
    summary = build_multiplet_summary(df)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n_components_observed"] == 2
    assert row["sep_ab_arcsec"] == pytest.approx(1.5, abs=1e-2)
    assert bool(row["is_color_consistent"]) is True


def test_single_quasar_control_adql_and_summary() -> None:
    sql = build_single_quasar_control_adql(GaiaConfig(), limit=50, fields=RUBIN_DDF_FIELDS)
    assert "c.n_components = 1" in sql
    assert "c.is_quasar = 'true'" in sql
    assert "TOP 50" in sql

    ctrl_df = pd.DataFrame(
        [
            {
                "lens_source_id": 9001,
                "source_id": 9001,
                "name": "DR4GaiaQSOControl1",
                "flag": 0,
                "n_components": 1,
                "component_id": 1,
                "n_obs": 45,
                "ra": 53.12,
                "dec": -27.80,
                "g_mag": 19.8,
                "g_flux": 220.0,
                "hesiod_score_mean": 0.72,
                "is_quasar": True,
                "redshift_qsoc": 1.45,
            }
        ]
    )
    summary = build_single_quasar_summary(ctrl_df)
    assert len(summary) == 1
    assert summary.iloc[0]["n_components_observed"] == 1
    assert summary.iloc[0]["flux_ratio_ba"] == pytest.approx(0.5)
    assert pd.isna(summary.iloc[0]["ra_b"])


def test_quad_gravlens_adql_and_four_image_summary() -> None:
    sql = build_quad_gravlens_adql(
        sector_where=SOUTHERN_EXTRAGALACTIC_SECTORS[1][1],
        limit=400,
        min_components=3,
        max_components=6,
    )
    assert "c.n_components BETWEEN 3 AND 6" in sql
    assert "c.flag = 0" in sql
    assert "ORDER BY" not in sql

    # Synthetic 4-image Einstein-cross configuration (~1.6" diameter)
    quad_df = pd.DataFrame(
        [
            {"lens_source_id": 5001, "source_id": 1, "name": "J0408-5354", "n_components": 4, "component_id": 1, "n_obs": 45, "ra": 62.0000, "dec": -53.0000, "g_mag": 18.9, "g_flux": 500.0, "is_quasar": True},
            {"lens_source_id": 5001, "source_id": 2, "name": "J0408-5354", "n_components": 4, "component_id": 2, "n_obs": 40, "ra": 62.0003, "dec": -53.0002, "g_mag": 19.2, "g_flux": 380.0, "is_quasar": True},
            {"lens_source_id": 5001, "source_id": 3, "name": "J0408-5354", "n_components": 4, "component_id": 3, "n_obs": 28, "ra": 61.9997, "dec": -53.0003, "g_mag": 19.8, "g_flux": 220.0, "is_quasar": False},
            {"lens_source_id": 5001, "source_id": 4, "name": "J0408-5354", "n_components": 4, "component_id": 4, "n_obs": 18, "ra": 62.0001, "dec": -52.9997, "g_mag": 20.4, "g_flux": 125.0, "is_quasar": False},
        ]
    )
    qsum = build_multiplet_summary(
        quad_df, min_observed_components=3, max_pairwise_sep_arcsec=3.8, min_third_comp_n_obs=6
    )
    assert len(qsum) == 1
    row = qsum.iloc[0]
    assert row["n_components_observed"] == 4
    assert row["quad_morphology"] == "QUAD_4PLUS"
    assert pd.notna(row["g_mag_c"]) and pd.notna(row["g_mag_d"])
    assert float(row["pairwise_max_sep_arcsec"]) < 2.5


def test_zero_pm_astrometry_gate_keeps_blended_quad_and_vetoes_star() -> None:
    sql = build_gdr3_astrometry_boxes_adql([(62.0, -53.0), (15.0, -40.0)])
    assert "FROM gaiadr3.gaia_source WHERE" in sql
    assert "classprob_dsc_combmod_star" in sql

    comp_df = pd.DataFrame(
        [
            # System 7001: genuine blended quad (zero parallax, high RUWE=2.4 apparent 6 mas/yr jitter, P_star=0)
            {"lens_source_id": 7001, "source_id": 1, "name": "QuadOK", "n_components": 3, "component_id": 1, "n_obs": 40, "ra": 62.0000, "dec": -53.0000, "g_mag": 19.0, "g_flux": 400.0, "is_quasar": True},
            {"lens_source_id": 7001, "source_id": 2, "name": "QuadOK", "n_components": 3, "component_id": 2, "n_obs": 35, "ra": 62.0003, "dec": -53.0002, "g_mag": 19.3, "g_flux": 300.0, "is_quasar": True},
            {"lens_source_id": 7001, "source_id": 3, "name": "QuadOK", "n_components": 3, "component_id": 3, "n_obs": 20, "ra": 61.9998, "dec": -53.0003, "g_mag": 20.1, "g_flux": 150.0, "is_quasar": False},
            # System 7002: QSO + foreground Galactic star projection (12 mas/yr crisp RUWE=1.01 star)
            {"lens_source_id": 7002, "source_id": 4, "name": "QSOStar", "n_components": 3, "component_id": 1, "n_obs": 40, "ra": 15.0000, "dec": -40.0000, "g_mag": 19.1, "g_flux": 380.0, "is_quasar": True},
            {"lens_source_id": 7002, "source_id": 5, "name": "QSOStar", "n_components": 3, "component_id": 2, "n_obs": 38, "ra": 15.0005, "dec": -40.0002, "g_mag": 19.4, "g_flux": 280.0, "is_quasar": False},
            {"lens_source_id": 7002, "source_id": 6, "name": "QSOStar", "n_components": 3, "component_id": 3, "n_obs": 25, "ra": 14.9997, "dec": -40.0003, "g_mag": 20.2, "g_flux": 140.0, "is_quasar": False},
        ]
    )
    mult_df = build_multiplet_summary(comp_df, min_observed_components=3, max_pairwise_sep_arcsec=4.0)
    gdr3_df = pd.DataFrame(
        [
            {"source_id": 101, "ra": 62.0000, "dec": -53.0000, "parallax": 0.2, "parallax_error": 0.4, "pmra": 5.5, "pmra_error": 0.8, "pmdec": -2.5, "pmdec_error": 0.8, "ruwe": 2.4, "classprob_dsc_combmod_star": 1e-6},
            {"source_id": 201, "ra": 15.0000, "dec": -40.0000, "parallax": -0.1, "parallax_error": 0.3, "pmra": 0.1, "pmra_error": 0.3, "pmdec": -0.1, "pmdec_error": 0.3, "ruwe": 1.02, "classprob_dsc_combmod_star": 1e-5},
            {"source_id": 202, "ra": 15.0005, "dec": -40.0002, "parallax": 0.8, "parallax_error": 0.3, "pmra": 10.0, "pmra_error": 0.4, "pmdec": -7.0, "pmdec_error": 0.4, "ruwe": 1.01, "classprob_dsc_combmod_star": 0.9999},
        ]
    )
    vetted = evaluate_zero_pm_gate(mult_df, comp_df, gdr3_df).set_index("lens_source_id")
    assert bool(vetted.loc[7001, "passes_zero_pm_gate"]) is True
    assert vetted.loc[7001, "astrometry_veto_reason"] == "OK_ZERO_PM"
    assert bool(vetted.loc[7002, "passes_zero_pm_gate"]) is False
    assert vetted.loc[7002, "astrometry_veto_reason"] == "STAR_PROPER_MOTION"


def test_compact_double_gravlens_self_join_adql() -> None:
    sql_var = build_compact_double_gravlens_adql(
        limit=3000,
        component_id=2,
        min_g_mag_std=0.050,
    )
    assert "FROM gaiadr4.grav_lens_component AS c" in sql_var
    assert "c.n_components = 2" in sql_var
    assert "c.component_id = 2" in sql_var
    assert "c.g_mag_std >= 0.0500" in sql_var
    assert "JOIN" not in sql_var
    assert "ORDER BY" not in sql_var

    sql_hes = build_compact_double_gravlens_adql(
        limit=2500,
        component_id=None,
        require_is_quasar=True,
        min_hesiod_score=0.65,
    )
    assert "c.hesiod_score_mean >= 0.6500" in sql_hes
    assert "c.is_quasar = 'true'" in sql_hes
