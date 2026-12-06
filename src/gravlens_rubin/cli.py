"""Command-line interface for the GravLens DR4 + Rubin Alerts strong-lensing pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from gravlens_rubin.astrometry import (
    associate_alerts_to_components,
    compute_centroid_axis_alignment,
    compute_dcr_diagnostics,
    tangent_plane_offsets,
)
from gravlens_rubin.config import load_config
from gravlens_rubin.cosmology import LensCosmologyInput, run_hierarchical_h0_inference
from gravlens_rubin.drw_model import (
    clean_and_bin_lightcurve,
    fit_blended_echo_drw,
    fit_microlensed_multiband_drw,
    fit_multi_image_quad_drw,
    fit_resolved_multiband_drw,
    simulate_lensed_multiband_lightcurve,
)
from gravlens_rubin.gemini_triage import (
    CandidateDossierSynthesizer,
    StampDecisionTriager,
    StampEmbedder,
    cosine_similarity,
)
from gravlens_rubin.io_gaia import (
    RUBIN_DDF_FIELDS,
    RUBIN_EXPANDED_SOUTH_FIELDS,
    RUBIN_WIDE_WFD_SOUTH_FIELDS,
    GaiaGravLensClient,
    _filter_transit_split_components,
    build_multiplet_summary,
    prepare_gaia_epoch_lightcurve,
)
from gravlens_rubin.io_legacy import (
    LegacySurveyDR10Client,
    render_legacy_dr10_panel,
    summarize_legacy_system,
    unpack_cutout_fits_bytes,
)
from gravlens_rubin.io_rubin import FinkLSSTClient, build_pitt_google_xmatch_sql
from gravlens_rubin.lens_environment import (
    DEFAULT_CONTROL_SIGHTLINES,
    calibrate_kappa_ext_catalog,
    fetch_environment_tractor_boxes,
)
from gravlens_rubin.lens_mass import (
    build_epl_fermat_slope_curve,
    fit_sie_shear_astrometry,
    infer_h0_from_delay,
)
from gravlens_rubin.model_router import ModelRouter
from gravlens_rubin.physics_plots import (
    build_joint_gaia_rubin_lightcurve,
    build_multi_image_quad_lightcurve,
    compute_shifted_overlap_and_corr,
    render_gaia_epoch_delay_panel,
    render_h0_hierarchy_summary_panel,
    render_joint_microlensing_panel,
    render_quad_fermat_and_gp_panel,
)
from gravlens_rubin.rubin_watch import (
    compute_watch_statuses,
    load_watch_state,
    render_watch_digest_markdown,
    save_watch_state,
    seed_state_from_cached_parquets,
    synthesize_routine_brief,
)
from gravlens_rubin.stamps import (
    compute_stamp_metrics,
    load_stamp_triplet,
    render_stamp_triplet_png,
    synthesize_stamp_triplet_fits,
)

app = typer.Typer(
    name="gravlens-rubin",
    help="Confirming Strongly Lensed Quasars & Time Delays (Gaia DR4 GravLens + Rubin Alerts).",
    no_args_is_help=True,
)
console = Console()


@app.command("smoke-test")
def smoke_test(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    true_delay: Annotated[float, typer.Option(help="Injected true time delay (days)")] = 35.0,
    live_gemini: Annotated[
        bool, typer.Option("--live-gemini", help="Call live Gemini API if GEMINI_API_KEY is set")
    ] = False,
) -> None:
    """Run an end-to-end offline verification on a synthetic GravLens DR4 + Rubin lensed quasar."""
    cfg = load_config(config)
    cfg.ensure_directories()
    out_dir = cfg.resolve_path(cfg.paths.outputs_dir) / "smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    console.rule("[bold cyan]GravLens DR4 + Rubin Alerts — End-to-End Smoke Test")

    # 1. Synthetic Gaia DR4 GravLens two-image multiplet in the Southern sky
    ra_a, dec_a = 150.12340, -25.45670
    dra_b_arcsec, ddec_b_arcsec = 0.85, 1.05  # sep = 1.35", PA ~ 39 deg
    ra_b = ra_a + dra_b_arcsec / (3600.0 * np.cos(np.deg2rad(dec_a)))
    dec_b = dec_a + ddec_b_arcsec / 3600.0
    components_df = pd.DataFrame(
        [
            {"lens_source_id": 9990001, "component_id": 0, "ra": ra_a, "dec": dec_a, "g_mag": 19.6, "g_flux": 240.0},
            {"lens_source_id": 9990001, "component_id": 1, "ra": ra_b, "dec": dec_b, "g_mag": 20.1, "g_flux": 156.0},
        ]
    )

    # 2. Synthetic Rubin alert centroids flickering along A and B + realistic Cerro Pachon transit MJDs
    rng = np.random.default_rng(cfg.project.random_seed)
    n_alerts = 30
    # Sample nighttime transit windows around local sidereal transit (airmass ~ 1.01 - 1.45)
    # Use sidereal day (0.99726957 d) starting near upper culmination of RA=150.12 deg at Cerro Pachon
    base_transit_mjd = 60900.785
    day_offsets = np.sort(rng.choice(np.arange(0, 240), size=n_alerts, replace=False))
    mjds = base_transit_mjd + day_offsets * 0.99726957 + rng.uniform(-0.10, 0.10, size=n_alerts)
    bands = rng.choice(["g", "r", "i"], size=n_alerts)
    is_b = rng.random(size=n_alerts) < 0.45
    alert_ra = np.where(is_b, ra_b, ra_a) + rng.normal(0.0, 0.04, size=n_alerts) / (
        3600.0 * np.cos(np.deg2rad(dec_a))
    )
    alert_dec = np.where(is_b, dec_b, dec_a) + rng.normal(0.0, 0.04, size=n_alerts) / 3600.0
    alerts_df = pd.DataFrame({"midpointMjdTai": mjds, "band": bands, "ra": alert_ra, "dec": alert_dec})

    associated = associate_alerts_to_components(
        alerts_df, components_df, match_radius_arcsec=cfg.astrometry.component_match_radius_arcsec
    )
    align = compute_centroid_axis_alignment(
        associated,
        lens_source_id=9990001,
        ra_a=ra_a,
        dec_a=dec_a,
        ra_b=ra_b,
        dec_b=dec_b,
        match_radius_arcsec=cfg.astrometry.component_match_radius_arcsec,
        min_epochs=cfg.astrometry.min_epochs_for_alignment,
    )
    dcr_results = compute_dcr_diagnostics(
        associated,
        ra_ref_deg=ra_a,
        dec_ref_deg=dec_a,
        pa_ab_deg=align.pa_ab_deg,
        site_lat_deg=cfg.rubin.site_lat_deg,
        site_lon_deg=cfg.rubin.site_lon_deg,
        site_elevation_m=cfg.rubin.site_elevation_m,
    )

    # 3. Synthetic multi-band Rubin ugrizy light curves + JAX tinygp DRW time-delay recovery
    resolved_lc, blended_lc = simulate_lensed_multiband_lightcurve(
        true_delay_days=true_delay,
        tau_days=110.0,
        flux_ratio=0.65,
        bands=("g", "r", "i"),
        n_epochs_per_band=45,
        seed=cfg.project.random_seed,
    )
    fit_res = fit_resolved_multiband_drw(
        resolved_lc,
        delay_min_days=-80.0,
        delay_max_days=80.0,
        delay_grid_steps=161,
        initial_flux_ratio=0.65,
    )
    blend_res = fit_blended_echo_drw(
        blended_lc,
        gaia_flux_ratio=0.65,
        delay_min_days=10.0,
        delay_max_days=80.0,
        delay_grid_steps=141,
    )

    # 4. Synthetic 30x30 FITS Science/Template/Difference stamps (lensed flicker vs. dipole artifact)
    comp_offsets = {"A": (0.0, 0.0), "B": (dra_b_arcsec, ddec_b_arcsec)}
    lens_fits = synthesize_stamp_triplet_fits(
        out_dir / "stamps",
        stem="lens_flicker_B",
        component_offsets_arcsec=comp_offsets,
        flickering_component="B",
        inject_dipole_artifact=False,
        seed=cfg.project.random_seed,
    )
    artifact_fits = synthesize_stamp_triplet_fits(
        out_dir / "stamps",
        stem="dipole_artifact_A",
        component_offsets_arcsec=comp_offsets,
        inject_dipole_artifact=True,
        seed=cfg.project.random_seed + 1,
    )

    lens_triplet = load_stamp_triplet(lens_fits["science"], lens_fits["template"], lens_fits["difference"])
    art_triplet = load_stamp_triplet(
        artifact_fits["science"], artifact_fits["template"], artifact_fits["difference"]
    )
    lens_metrics = compute_stamp_metrics(lens_triplet, component_offsets_arcsec=comp_offsets)
    art_metrics = compute_stamp_metrics(art_triplet, component_offsets_arcsec=comp_offsets)

    lens_png = render_stamp_triplet_png(
        lens_triplet,
        component_offsets_arcsec=comp_offsets,
        title="Synthetic GravLens 9990001 — Off-Center Component B Flicker",
        out_path=out_dir / "lens_flicker_B_triplet.png",
    )
    art_png = render_stamp_triplet_png(
        art_triplet,
        component_offsets_arcsec=comp_offsets,
        title="Synthetic Control — Dipole Subtraction Artifact",
        out_path=out_dir / "dipole_artifact_A_triplet.png",
    )

    # 5. Gemini embedding & calibrated decision triage (dry-run unless --live-gemini)
    dry_run = not live_gemini
    router = ModelRouter(cfg.model_router)
    embedder = StampEmbedder(cfg.gemini, router=router, dry_run=dry_run)
    triager = StampDecisionTriager(cfg.gemini, router=router, dry_run=dry_run)

    emb_lens = embedder.embed_png(lens_png)
    emb_art = embedder.embed_png(art_png)
    emb_sim = cosine_similarity(emb_lens, emb_art)

    triage_lens = triager.triage_stamp(
        "synthetic_9990001_B",
        lens_png,
        {
            "peak_snr": round(lens_metrics.peak_snr, 2),
            "dipole_asymmetry": round(lens_metrics.dipole_asymmetry, 3),
            "peak_nearest_component": lens_metrics.peak_nearest_component,
            "peak_offset_from_component_arcsec": round(lens_metrics.peak_offset_from_component_arcsec, 3),
            "axis_elongation_ratio": round(align.elongation_ratio, 2),
        },
    )
    triage_art = triager.triage_stamp(
        "synthetic_dipole_ctrl",
        art_png,
        {
            "peak_snr": round(art_metrics.peak_snr, 2),
            "dipole_asymmetry": round(art_metrics.dipole_asymmetry, 3),
            "peak_nearest_component": art_metrics.peak_nearest_component,
            "peak_offset_from_component_arcsec": round(art_metrics.peak_offset_from_component_arcsec, 3),
        },
    )

    table = Table(title="End-to-End Smoke Test Diagnostics")
    table.add_column("Stage", style="cyan")
    table.add_column("Metric / Result", style="green")
    table.add_row(
        "Astrometry Alignment",
        f"sep={align.sep_ab_arcsec:.2f}\" PA={align.pa_ab_deg:.1f} deg "
        f"elongation={align.elongation_ratio:.2f} frac_B={align.fraction_near_b:.2f} "
        f"aligned={align.is_axis_aligned}",
    )
    table.add_row("DCR Bands Evaluated", ", ".join(f"{r.band}(n={r.n_epochs}, X={r.mean_airmass:.2f})" for r in dcr_results))
    table.add_row(
        "JAX tinygp Resolved DRW",
        f"true={true_delay:.1f}d -> fit={fit_res.delay_days:.2f} +/- {fit_res.delay_err_days:.2f}d "
        f"(dBIC={fit_res.delta_bic:.1f})",
    )
    table.add_row(
        "JAX tinygp Blended Echo",
        f"true={true_delay:.1f}d -> fit={blend_res.delay_days:.2f} +/- {blend_res.delay_err_days:.2f}d "
        f"(dBIC={blend_res.delta_bic:.1f})",
    )
    table.add_row(
        f"Gemini Embedding ({cfg.gemini.embedding_model})",
        f"dim={len(emb_lens)} mode={'dry_run' if embedder.dry_run else 'live'} cos_sim(lens, artifact)={emb_sim:.3f}",
    )
    table.add_row(
        f"Gemini Decision ({cfg.gemini.decision_model})",
        f"lens={triage_lens.disposition} ({triage_lens.morphology_class}) | "
        f"artifact={triage_art.disposition} ({triage_art.morphology_class})",
    )
    console.print(table)
    console.print(f"[bold]Saved composite PNGs and synthetic FITS to:[/bold] {out_dir}")


@app.command("fetch-gaia")
def fetch_gaia(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Max seed rows from gaiadr4.grav_lens_component")] = None,
    rubin_ddfs: Annotated[
        bool, typer.Option("--rubin-ddfs", help="Restrict query to the 5 Rubin Deep Drilling Fields")
    ] = False,
    expanded_south: Annotated[
        bool, typer.Option("--expanded-south", help="Query expanded Rubin-active Southern fields")
    ] = False,
    wfd_south: Annotated[
        bool, typer.Option("--wfd-south", help="Query wider Southern Wide-Fast-Deep fields")
    ] = False,
    min_hesiod: Annotated[
        float | None, typer.Option("--min-hesiod", help="Minimum hesiod_score_mean filter")
    ] = None,
    quasars_only: Annotated[
        bool, typer.Option("--quasars-only", help="Require is_quasar = true in GravLens")
    ] = False,
    min_sep: Annotated[float | None, typer.Option("--min-sep", help="Minimum AB separation (arcsec)")] = None,
    max_sep: Annotated[float | None, typer.Option("--max-sep", help="Maximum AB separation (arcsec)")] = None,
    min_comp_nobs: Annotated[
        int | None, typer.Option("--min-comp-nobs", help="Minimum Gaia n_obs required on both A and B")
    ] = None,
    min_g_mag: Annotated[
        float | None, typer.Option("--min-g-mag", help="Minimum G magnitude of primary A (reject bright stars)")
    ] = None,
    max_delta_g: Annotated[
        float | None, typer.Option("--max-delta-g", help="Maximum |G_B - G_A| magnitude difference")
    ] = None,
    out_components: Annotated[Path | None, typer.Option("--out-components", help="Output components Parquet")] = None,
    out_multiplets: Annotated[Path | None, typer.Option("--out-multiplets", help="Output multiplets Parquet")] = None,
) -> None:
    """Query ESA Gaia DR4 TAP for Southern-sky GravLens candidate multiplets."""
    cfg = load_config(config)
    cfg.ensure_directories()
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    comp_path = cfg.resolve_path(out_components) if out_components else (raw_dir / "gaia_gravlens_components.parquet")
    mult_path = cfg.resolve_path(out_multiplets) if out_multiplets else (raw_dir / "gaia_gravlens_multiplets.parquet")
    fields = (
        RUBIN_WIDE_WFD_SOUTH_FIELDS
        if wfd_south
        else (RUBIN_EXPANDED_SOUTH_FIELDS if expanded_south else (RUBIN_DDF_FIELDS if rubin_ddfs else None))
    )

    with GaiaGravLensClient(cfg.gaia) as client:
        components_df, multiplets_df = client.fetch_candidates(
            limit=limit,
            fields=fields,
            min_hesiod_score=min_hesiod,
            quasars_only=quasars_only,
            min_separation_arcsec=min_sep,
            max_separation_arcsec=max_sep,
            min_comp_n_obs=min_comp_nobs,
            min_g_mag_a=min_g_mag,
            max_delta_g_mag=max_delta_g,
            components_out=comp_path,
            multiplets_out=mult_path,
        )

    console.print(
        f"[green]Fetched {len(components_df)} component rows -> {len(multiplets_df)} multiplets.[/green]\n"
        f"  Components: {comp_path}\n"
        f"  Multiplets: {mult_path}"
    )


@app.command("fetch-quads")
def fetch_quads(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    limit_per_sector: Annotated[
        int, typer.Option("--limit-per-sector", help="Seed rows per Southern extragalactic cap")
    ] = 220,
    min_components: Annotated[
        int, typer.Option("--min-components", help="Minimum clean observed components (3 or 4)")
    ] = 3,
    max_components: Annotated[
        int, typer.Option("--max-components", help="Maximum catalog components")
    ] = 6,
    max_sep: Annotated[
        float, typer.Option("--max-sep", help="Max pairwise separation across multiplet (arcsec)")
    ] = 4.5,
    min_hesiod: Annotated[
        float | None, typer.Option("--min-hesiod", help="Optional minimum HESIOD score")
    ] = None,
    min_c_nobs: Annotated[
        int, typer.Option("--min-c-nobs", help="Minimum Gaia transits on 3rd component C")
    ] = 4,
    min_g_mag: Annotated[
        float, typer.Option("--min-g-mag", help="Minimum G magnitude of primary A")
    ] = 16.5,
    rubin_footprint: Annotated[
        bool, typer.Option("--rubin-footprint/--all-caps", help="Target active Rubin Southern fields")
    ] = True,
    include_unscored: Annotated[
        bool, typer.Option("--include-unscored", help="Include G>20 / blended systems lacking BP/RP HESIOD scores")
    ] = False,
    filter_zero_pm: Annotated[
        bool, typer.Option("--filter-zero-pm", help="Veto Galactic star asterisms via Gaia DR3 parallax and PM")
    ] = False,
    out_components: Annotated[
        Path, typer.Option("--out-components", help="Output quad components Parquet")
    ] = Path("data/raw/gaia_sweep5_quad_components.parquet"),
    out_multiplets: Annotated[
        Path, typer.Option("--out-multiplets", help="Output quad multiplets Parquet")
    ] = Path("data/raw/gaia_sweep5_quad_multiplets.parquet"),
) -> None:
    """Query ESA Gaia DR4 TAP across Southern extragalactic caps for 3- to 6-image quad/triple lenses."""
    cfg = load_config(config)
    cfg.ensure_directories()
    comp_path = cfg.resolve_path(out_components)
    mult_path = cfg.resolve_path(out_multiplets)

    with GaiaGravLensClient(cfg.gaia) as client:
        components_df, multiplets_df = client.fetch_quad_candidates(
            limit_per_sector=limit_per_sector,
            min_components=min_components,
            max_components=max_components,
            max_pairwise_sep_arcsec=max_sep,
            min_hesiod_score=min_hesiod,
            min_third_comp_n_obs=min_c_nobs,
            min_g_mag_a=min_g_mag,
            rubin_footprint_only=rubin_footprint,
            include_unscored=include_unscored,
            filter_zero_pm=filter_zero_pm,
            components_out=comp_path,
            multiplets_out=mult_path,
        )

    n_4plus = int((multiplets_df["n_components_observed"] >= 4).sum()) if not multiplets_df.empty else 0
    n_3img = int((multiplets_df["n_components_observed"] == 3).sum()) if not multiplets_df.empty else 0
    console.print(
        f"[green]Fetched {len(components_df)} component rows -> {len(multiplets_df)} compact quad/triple systems "
        f"(4+ images: {n_4plus}, 3 images: {n_3img}).[/green]\n"
        f"  Components: {comp_path}\n"
        f"  Multiplets: {mult_path}"
    )


@app.command("fetch-controls")
def fetch_controls(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    limit: Annotated[int, typer.Option("--limit", help="Max single-quasar control rows")] = 100,
    expanded_south: Annotated[
        bool, typer.Option("--expanded-south", help="Query expanded Rubin-active Southern fields")
    ] = False,
    wfd_south: Annotated[
        bool, typer.Option("--wfd-south", help="Query wider Southern Wide-Fast-Deep fields")
    ] = False,
    min_hesiod: Annotated[float | None, typer.Option("--min-hesiod", help="Optional minimum hesiod_score_mean")] = None,
    g_mag_min: Annotated[float, typer.Option("--g-mag-min", help="Minimum G magnitude")] = 18.0,
    g_mag_max: Annotated[float, typer.Option("--g-mag-max", help="Maximum G magnitude")] = 21.2,
    min_nobs: Annotated[int, typer.Option("--min-nobs", help="Minimum Gaia n_obs")] = 11,
    out_components: Annotated[Path | None, typer.Option("--out-components", help="Output components Parquet")] = None,
    out_controls: Annotated[Path | None, typer.Option("--out-controls", help="Output control targets Parquet")] = None,
) -> None:
    """Fetch isolated n_components = 1 Gaia DR4 single quasars for empirical FPR calibration."""
    cfg = load_config(config)
    cfg.ensure_directories()
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    comp_path = cfg.resolve_path(out_components) if out_components else (raw_dir / "gaia_control_components.parquet")
    ctrl_path = cfg.resolve_path(out_controls) if out_controls else (raw_dir / "gaia_control_targets.parquet")
    fields = RUBIN_EXPANDED_SOUTH_FIELDS if expanded_south else RUBIN_DDF_FIELDS

    with GaiaGravLensClient(cfg.gaia) as client:
        components_df, controls_df = client.fetch_single_quasar_controls(
            limit=limit,
            fields=fields,
            min_hesiod_score=min_hesiod,
            g_mag_min=g_mag_min,
            g_mag_max=g_mag_max,
            min_n_obs=min_nobs,
            components_out=comp_path,
            controls_out=ctrl_path,
        )

    console.print(
        f"[green]Fetched {len(components_df)} single-quasar control rows -> {len(controls_df)} targets.[/green]\n"
        f"  Components: {comp_path}\n"
        f"  Controls:   {ctrl_path}"
    )


@app.command("fetch-benchmark")
def fetch_benchmark(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    benchmark_csv: Annotated[
        Path, typer.Option("--benchmark-csv", help="Path to gravlens_dr4_benchmark63.csv")
    ] = Path("configs/gravlens_dr4_benchmark63.csv"),
    dec_max: Annotated[float, typer.Option("--dec-max", help="Southern footprint Dec cap (deg)")] = 15.0,
) -> None:
    """Fetch Gaia DR4 GravLens records for the Southern subset of the 63 published benchmark lenses."""
    cfg = load_config(config)
    cfg.ensure_directories()
    csv_path = cfg.resolve_path(benchmark_csv)
    bench = pd.read_csv(csv_path)
    south = bench[bench["dec"] <= dec_max].copy()
    source_ids = south["source_id_1"].dropna().astype("int64").tolist()

    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    comp_path = raw_dir / "gaia_benchmark_components.parquet"
    mult_path = raw_dir / "gaia_benchmark_multiplets.parquet"

    with GaiaGravLensClient(cfg.gaia) as client:
        components_df, multiplets_df = client.fetch_by_source_ids(
            source_ids,
            components_out=comp_path,
            multiplets_out=mult_path,
        )

    if not multiplets_df.empty:
        meta_cols = ["name", "rank", "p_lens", "gaia_dt_days", "gaia_dt_err_days", "gaia_dt_method"]
        multiplets_df = multiplets_df.merge(
            south[meta_cols].drop_duplicates(subset=["name"]),
            on="name",
            how="left",
        ).sort_values(["gaia_dt_days", "rank"], ascending=[True, True], na_position="last")
        multiplets_df.to_parquet(mult_path, index=False)

    console.print(
        f"[green]Fetched {len(components_df)} benchmark component rows -> "
        f"{len(multiplets_df)} Southern GravLens benchmark multiplets.[/green]\n"
        f"  Components: {comp_path}\n"
        f"  Multiplets: {mult_path}"
    )


@app.command("match-rubin")
def match_rubin(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    multiplets: Annotated[Path | None, typer.Option("--multiplets", help="Input multiplets Parquet")] = None,
    sources_out: Annotated[Path | None, typer.Option("--sources-out", help="Output Rubin diaSources Parquet")] = None,
    fp_out: Annotated[Path | None, typer.Option("--fp-out", help="Output Rubin forced-photometry Parquet")] = None,
    stamps_dir: Annotated[Path | None, typer.Option("--stamps-dir", help="Output FITS stamps directory")] = None,
    max_targets: Annotated[int, typer.Option("--max-targets", help="Max multiplets to query in Fink")] = 50,
    skip_first: Annotated[int, typer.Option("--skip-first", help="Skip first N rows of multiplets table")] = 0,
    color_consistent_only: Annotated[
        bool, typer.Option("--color-consistent-only", help="Only query BP/RP or Wasserstein color-consistent pairs")
    ] = False,
    download_stamps: Annotated[
        bool, typer.Option("--download-stamps", help="Download FITS Science/Template/Diff triplets")
    ] = False,
) -> None:
    """Cross-match local Gaia DR4 GravLens multiplets against world-public Fink LSST alerts."""
    cfg = load_config(config)
    cfg.ensure_directories()
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    target_stamps_dir = cfg.resolve_path(stamps_dir) if stamps_dir else cfg.resolve_path(cfg.paths.stamps_dir)
    mult_path = cfg.resolve_path(multiplets) if multiplets else (raw_dir / "gaia_gravlens_multiplets.parquet")
    if not mult_path.exists():
        raise typer.BadParameter(f"Missing {mult_path}. Run `gravlens-rubin fetch-gaia` first.")

    multiplets_df = pd.read_parquet(mult_path)
    if skip_first > 0:
        multiplets_df = multiplets_df.iloc[skip_first:]
    if color_consistent_only and "is_color_consistent" in multiplets_df.columns:
        multiplets_df = multiplets_df[multiplets_df["is_color_consistent"].fillna(False)]

    with FinkLSSTClient(cfg.rubin) as client:
        sources_df, fp_df = client.match_multiplets(
            multiplets_df,
            max_targets=max_targets,
            download_stamps=download_stamps,
            stamps_dir=target_stamps_dir,
            max_stamps_per_target=cfg.stamps.max_stamps_per_target,
        )

    src_out = cfg.resolve_path(sources_out) if sources_out else (raw_dir / "rubin_fink_sources.parquet")
    fp_out_path = cfg.resolve_path(fp_out) if fp_out else (raw_dir / "rubin_fink_forced_phot.parquet")
    src_out.parent.mkdir(parents=True, exist_ok=True)
    fp_out_path.parent.mkdir(parents=True, exist_ok=True)
    sources_df.to_parquet(src_out, index=False)
    fp_df.to_parquet(fp_out_path, index=False)
    console.print(
        f"[green]Matched {len(sources_df)} Rubin diaSources and {len(fp_df)} forced-photometry rows.[/green]\n"
        f"  Sources: {src_out}\n"
        f"  Forced Phot: {fp_out_path}"
    )


def _filter_clean_rubin_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Reject Rubin subtraction dipoles, centroid failures, and satellite glint trails."""
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    for flag_col in ("isDipole", "centroid_flag", "glint_trail"):
        if flag_col in df.columns:
            mask &= ~df[flag_col].fillna(False).astype(bool)
    return df.loc[mask]


@app.command("fit-delays")
def fit_delays(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    multiplets: Annotated[Path | None, typer.Option("--multiplets", help="Input multiplets Parquet")] = None,
    components: Annotated[Path | None, typer.Option("--components", help="Input components Parquet")] = None,
    sources: Annotated[Path | None, typer.Option("--sources", help="Input Rubin diaSources Parquet")] = None,
    forced_phot: Annotated[Path | None, typer.Option("--forced-phot", help="Input Rubin forced-phot Parquet")] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Output time-delay fits Parquet")] = None,
    delay_min: Annotated[float | None, typer.Option("--delay-min", help="Override min delay (days)")] = None,
    delay_max: Annotated[float | None, typer.Option("--delay-max", help="Override max delay (days)")] = None,
    min_component_span: Annotated[
        float | None, typer.Option("--min-component-span", help="Min temporal span (days) on both A and B")
    ] = None,
    mad_sigma: Annotated[
        float, typer.Option("--mad-sigma", help="MAD outlier rejection threshold (0 disables)")
    ] = 5.0,
    bin_days: Annotated[
        float, typer.Option("--bin-days", help="Inverse-variance nightly bin width in days (0 disables)")
    ] = 0.5,
) -> None:
    """Fit dipole-free multi-band JAX tinygp DRW time delays on matched Gaia DR4 + Rubin light curves."""
    cfg = load_config(config)
    cfg.ensure_directories()
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    proc_dir = cfg.resolve_path(cfg.paths.processed_dir)
    mult_path = cfg.resolve_path(multiplets) if multiplets else (raw_dir / "gaia_gravlens_multiplets.parquet")
    comp_path = cfg.resolve_path(components) if components else (raw_dir / "gaia_gravlens_components.parquet")
    src_path = cfg.resolve_path(sources) if sources else (raw_dir / "rubin_fink_sources.parquet")
    fp_path = cfg.resolve_path(forced_phot) if forced_phot else (raw_dir / "rubin_fink_forced_phot.parquet")

    for req_path in (mult_path, comp_path, src_path):
        if not req_path.exists():
            raise typer.BadParameter(f"Missing {req_path}. Run fetch-gaia and match-rubin first.")

    multiplets_df = pd.read_parquet(mult_path)
    components_df = pd.read_parquet(comp_path)
    sources_df = pd.read_parquet(src_path)
    fp_df = pd.read_parquet(fp_path) if fp_path.exists() else pd.DataFrame()

    d_min = delay_min if delay_min is not None else cfg.drw_model.delay_min_days
    d_max = delay_max if delay_max is not None else cfg.drw_model.delay_max_days
    min_comp_span_req = (
        min_component_span if min_component_span is not None else cfg.drw_model.min_component_span_days
    )

    rows: list[dict] = []
    for row in multiplets_df.itertuples(index=False):
        lens_id = int(row.lens_source_id)
        sub_src_raw = sources_df[sources_df["lens_source_id"] == lens_id] if not sources_df.empty else pd.DataFrame()
        sub_src = _filter_clean_rubin_sources(sub_src_raw)
        sub_fp = fp_df[fp_df["lens_source_id"] == lens_id] if not fp_df.empty else pd.DataFrame()
        if len(sub_src) < cfg.drw_model.min_total_epochs and len(sub_fp) < cfg.drw_model.min_total_epochs:
            continue

        sub_comps_raw = components_df[components_df["lens_source_id"] == lens_id]
        sub_comps = _filter_transit_split_components(sub_comps_raw)
        has_pair = (
            pd.notna(getattr(row, "ra_b", np.nan))
            and pd.notna(getattr(row, "dec_b", np.nan))
            and len(sub_comps) >= 2
        )
        assoc = (
            associate_alerts_to_components(
                sub_src, sub_comps, match_radius_arcsec=cfg.astrometry.component_match_radius_arcsec
            )
            if not sub_src.empty and not sub_comps.empty
            else pd.DataFrame()
        )
        align = (
            compute_centroid_axis_alignment(
                assoc,
                lens_source_id=lens_id,
                ra_a=float(row.ra_a),
                dec_a=float(row.dec_a),
                ra_b=float(row.ra_b),
                dec_b=float(row.dec_b),
                match_radius_arcsec=cfg.astrometry.component_match_radius_arcsec,
                min_epochs=cfg.astrometry.min_epochs_for_alignment,
            )
            if has_pair and not assoc.empty
            else None
        )

        # Map each Rubin diaObjectId to its nearest Gaia DR4 component (A or B) using clean median alert coords
        lc_ab_fp = pd.DataFrame()
        if (
            has_pair
            and not assoc.empty
            and not sub_fp.empty
            and "diaObjectId" in assoc.columns
            and "diaObjectId" in sub_fp.columns
        ):
            obj_coords = (
                assoc.groupby("diaObjectId", as_index=False)
                .agg(ra=("ra", "median"), dec=("dec", "median"))
            )
            obj_assoc = associate_alerts_to_components(
                obj_coords, sub_comps, match_radius_arcsec=cfg.astrometry.component_match_radius_arcsec
            )
            obj_to_comp = dict(
                zip(obj_assoc["diaObjectId"].astype(str), obj_assoc["matched_component_label"], strict=True)
            )
            f_col = "scienceFlux" if "scienceFlux" in sub_fp.columns and sub_fp["scienceFlux"].notna().any() else "psfFlux"
            e_col = "scienceFluxErr" if f_col == "scienceFlux" else "psfFluxErr"
            if f_col in sub_fp.columns and e_col in sub_fp.columns:
                fp_mapped = sub_fp.copy()
                fp_mapped["component"] = fp_mapped["diaObjectId"].astype(str).map(obj_to_comp)
                lc_ab_fp = (
                    fp_mapped[fp_mapped["component"].isin(["A", "B"])]
                    .rename(columns={"midpointMjdTai": "mjd", f_col: "flux", e_col: "flux_err"})
                    .dropna(subset=["mjd", "flux", "flux_err", "band"])
                )
                if not lc_ab_fp.empty:
                    lc_ab_fp = clean_and_bin_lightcurve(
                        lc_ab_fp, mad_sigma=mad_sigma, bin_width_days=bin_days
                    )
                if len(lc_ab_fp) > 260:
                    lc_ab_fp = lc_ab_fp.sort_values("mjd").iloc[:: max(len(lc_ab_fp) // 260, 1)]

        # Fallback resolved series from dipole-free diaSources
        lc_ab_src = pd.DataFrame()
        if has_pair and not assoc.empty:
            flux_col = "scienceFlux" if "scienceFlux" in assoc.columns and assoc["scienceFlux"].notna().any() else "psfFlux"
            err_col = "scienceFluxErr" if flux_col == "scienceFlux" else "psfFluxErr"
            lc_src = assoc.rename(
                columns={
                    "midpointMjdTai": "mjd",
                    flux_col: "flux",
                    err_col: "flux_err",
                    "matched_component_label": "component",
                }
            )
            lc_ab_src = lc_src[lc_src["component"].isin(["A", "B"])].dropna(subset=["mjd", "flux", "flux_err", "band"])
            if not lc_ab_src.empty:
                lc_ab_src = clean_and_bin_lightcurve(
                    lc_ab_src, mad_sigma=mad_sigma, bin_width_days=bin_days
                )

        lc_ab = (
            lc_ab_fp
            if (
                not lc_ab_fp.empty
                and lc_ab_fp["component"].nunique() == 2
                and int((lc_ab_fp["component"] == "A").sum()) >= 5
                and int((lc_ab_fp["component"] == "B").sum()) >= 5
            )
            else lc_ab_src
        )
        resolved_source = "forced_phot" if lc_ab is lc_ab_fp else "dia_source"

        lc_blend = pd.DataFrame()
        if not sub_fp.empty and {"midpointMjdTai", "band"}.issubset(sub_fp.columns):
            f_col = "scienceFlux" if "scienceFlux" in sub_fp.columns and sub_fp["scienceFlux"].notna().any() else "psfFlux"
            e_col = "scienceFluxErr" if f_col == "scienceFlux" else "psfFluxErr"
            if f_col in sub_fp.columns and e_col in sub_fp.columns:
                lc_blend = sub_fp.rename(
                    columns={"midpointMjdTai": "mjd", f_col: "flux", e_col: "flux_err"}
                ).dropna(subset=["mjd", "flux", "flux_err", "band"])
                if not lc_blend.empty:
                    lc_blend = clean_and_bin_lightcurve(
                        lc_blend, mad_sigma=mad_sigma, bin_width_days=bin_days
                    )
        if len(lc_blend) < cfg.drw_model.min_total_epochs and not assoc.empty:
            f_col = "scienceFlux" if "scienceFlux" in assoc.columns and assoc["scienceFlux"].notna().any() else "psfFlux"
            e_col = "scienceFluxErr" if f_col == "scienceFlux" else "psfFluxErr"
            lc_blend = assoc.rename(
                columns={"midpointMjdTai": "mjd", f_col: "flux", e_col: "flux_err"}
            ).dropna(subset=["mjd", "flux", "flux_err", "band"])
            if not lc_blend.empty:
                lc_blend = clean_and_bin_lightcurve(
                    lc_blend, mad_sigma=mad_sigma, bin_width_days=bin_days
                )

        span_a = np.nan
        span_b = np.nan
        total_span = np.nan
        try:
            if (
                has_pair
                and not lc_ab.empty
                and lc_ab["component"].nunique() == 2
                and len(lc_ab) >= cfg.drw_model.min_total_epochs
                and int((lc_ab["component"] == "A").sum()) >= 4
                and int((lc_ab["component"] == "B").sum()) >= 4
            ):
                mjd_a = lc_ab.loc[lc_ab["component"] == "A", "mjd"]
                mjd_b = lc_ab.loc[lc_ab["component"] == "B", "mjd"]
                span_a = float(mjd_a.max() - mjd_a.min())
                span_b = float(mjd_b.max() - mjd_b.min())
                total_span = float(lc_ab["mjd"].max() - lc_ab["mjd"].min())
                res = fit_resolved_multiband_drw(
                    lc_ab,
                    delay_min_days=d_min,
                    delay_max_days=d_max,
                    delay_grid_steps=cfg.drw_model.delay_grid_steps,
                    tau_min_days=cfg.drw_model.tau_min_days,
                    tau_max_days=cfg.drw_model.tau_max_days,
                    microlensing_poly_order=cfg.drw_model.microlensing_poly_order,
                    initial_flux_ratio=float(row.flux_ratio_ba) if pd.notna(row.flux_ratio_ba) else None,
                )
                mode_label = f"{res.mode}_{resolved_source}"
            elif len(lc_blend) >= cfg.drw_model.min_total_epochs:
                r_gaia = float(row.flux_ratio_ba) if pd.notna(row.flux_ratio_ba) and row.flux_ratio_ba > 0 else 0.5
                if len(lc_blend) > 250:
                    lc_blend = lc_blend.sort_values("mjd").iloc[:: max(len(lc_blend) // 250, 1)]
                total_span = float(lc_blend["mjd"].max() - lc_blend["mjd"].min())
                blend_d_min = max(5.0, abs(d_min) * 0.025) if d_min < 0 else max(d_min, 0.5)
                blend_d_max = max(d_max, blend_d_min + 10.0)
                blend_steps = max(int(round(blend_d_max - blend_d_min)) + 1, 101)
                res = fit_blended_echo_drw(
                    lc_blend,
                    gaia_flux_ratio=min(r_gaia, 1.0),
                    delay_min_days=blend_d_min,
                    delay_max_days=blend_d_max,
                    delay_grid_steps=blend_steps,
                    tau_min_days=cfg.drw_model.tau_min_days,
                    tau_max_days=cfg.drw_model.tau_max_days,
                )
                mode_label = res.mode
            else:
                continue
        except Exception as exc:
            console.print(f"[yellow]Skipping {lens_id}: {exc}[/yellow]")
            continue

        if mode_label.startswith("resolved_pair") and (
            not np.isfinite(span_a) or not np.isfinite(span_b) or min(span_a, span_b) < min_comp_span_req
        ):
            fit_quality = "SHORT_OVERLAP"
        elif not res.is_interior_optimum:
            fit_quality = "BOUNDARY_HIT"
        elif not np.isfinite(total_span) or total_span < min_comp_span_req:
            fit_quality = "SHORT_BASELINE"
        else:
            fit_quality = "CONVERGED"

        rows.append(
            {
                "lens_source_id": lens_id,
                "name": str(getattr(row, "name", "")),
                "mode": mode_label,
                "delay_days": res.delay_days,
                "delay_err_days": res.delay_err_days,
                "tau_days": res.tau_days,
                "flux_ratio": res.flux_ratio,
                "delta_log_likelihood": res.delta_log_likelihood,
                "delta_bic": res.delta_bic,
                "n_epochs": res.n_epochs,
                "n_raw_alerts": int(len(sub_src_raw)),
                "n_clean_alerts": int(len(sub_src)),
                "span_a_days": span_a,
                "span_b_days": span_b,
                "total_span_days": total_span,
                "hit_delay_bound": res.hit_delay_bound,
                "hit_tau_bound": res.hit_tau_bound,
                "hit_flux_ratio_bound": res.hit_flux_ratio_bound,
                "is_interior_optimum": res.is_interior_optimum,
                "fit_quality": fit_quality,
                "axis_elongation": align.elongation_ratio if align is not None else np.nan,
                "fraction_near_b": align.fraction_near_b if align is not None else np.nan,
                "is_axis_aligned": align.is_axis_aligned if align is not None else False,
            }
        )

    out_path = cfg.resolve_path(out) if out else (proc_dir / "time_delay_fits.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    console.print(f"[green]Completed dipole-free DRW time-delay fits for {len(rows)} candidates -> {out_path}[/green]")


@app.command("triage-stamps")
def triage_stamps(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    stamps_dir: Annotated[Path | None, typer.Option("--stamps-dir", help="Input FITS stamps directory")] = None,
    components: Annotated[Path | None, typer.Option("--components", help="Input Gaia components Parquet")] = None,
    sources: Annotated[Path | None, typer.Option("--sources", help="Input Rubin diaSources Parquet")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir", help="Output triage directory")] = None,
    benchmark_embeddings: Annotated[
        Path | None, typer.Option("--benchmark-embeddings", help="Optional .npz of confirmed-lens embeddings")
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Run offline heuristic fallback")] = False,
) -> None:
    """Embed downloaded FITS triplets with gemini-embedding-2 and triage with gemini-decision-1."""
    cfg = load_config(config)
    cfg.ensure_directories()
    target_stamps_dir = cfg.resolve_path(stamps_dir) if stamps_dir else cfg.resolve_path(cfg.paths.stamps_dir)
    target_out_dir = cfg.resolve_path(out_dir) if out_dir else (cfg.resolve_path(cfg.paths.outputs_dir) / "triage")
    target_out_dir.mkdir(parents=True, exist_ok=True)

    diff_files = sorted(target_stamps_dir.rglob("*_difference.fits"))
    if not diff_files:
        console.print(f"[yellow]No *_difference.fits triplets found in {target_stamps_dir}.[/yellow]")
        raise typer.Exit(code=0)

    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    comp_path = cfg.resolve_path(components) if components else (raw_dir / "gaia_gravlens_components.parquet")
    src_path = cfg.resolve_path(sources) if sources else (raw_dir / "rubin_fink_sources.parquet")
    components_df = pd.read_parquet(comp_path) if comp_path.exists() else pd.DataFrame()
    sources_df = pd.read_parquet(src_path) if src_path.exists() else pd.DataFrame()

    bench_vecs: list[np.ndarray] = []
    if benchmark_embeddings is not None:
        bp = cfg.resolve_path(benchmark_embeddings)
        if bp.exists():
            npz = np.load(bp)
            bench_vecs = [npz[k] for k in npz.files]

    router = ModelRouter(cfg.model_router)
    embedder = StampEmbedder(cfg.gemini, router=router, dry_run=dry_run or None)
    triager = StampDecisionTriager(cfg.gemini, router=router, dry_run=dry_run or None)

    triage_rows: list[dict] = []
    embeddings: dict[str, np.ndarray] = {}

    for diff_path in diff_files:
        stem = diff_path.name.removesuffix("_difference.fits")
        sci_path = diff_path.with_name(f"{stem}_science.fits")
        tpl_path = diff_path.with_name(f"{stem}_template.fits")
        if not (sci_path.exists() and tpl_path.exists()):
            continue

        lens_id_str = diff_path.parent.name
        target_id = f"{lens_id_str}_{stem}"
        triplet = load_stamp_triplet(
            sci_path, tpl_path, diff_path, pixel_scale_arcsec=cfg.stamps.pixel_scale_arcsec
        )

        # Overlay exact Gaia DR4 GravLens component positions using FITS WCS when available
        comp_offsets: dict[str, tuple[float, float]] | None = None
        comp_sky: dict[str, tuple[float, float]] | None = None
        extra_meta: dict[str, object] = {}
        if not components_df.empty and lens_id_str.isdigit():
            sub_comps_raw = components_df[components_df["lens_source_id"] == int(lens_id_str)]
            sub_comps = _filter_transit_split_components(sub_comps_raw).sort_values(
                by=["g_mag", "g_flux"], ascending=[True, False], na_position="last"
            )
            if not sub_comps.empty:
                ra_c = float(sub_comps["ra"].mean())
                dec_c = float(sub_comps["dec"].mean())
                if not sources_df.empty and "diaSourceId" in sources_df.columns:
                    match_src = sources_df[sources_df["diaSourceId"].astype(str) == stem]
                    if not match_src.empty:
                        src_row = match_src.iloc[0]
                        ra_c = float(src_row["ra"])
                        dec_c = float(src_row["dec"])
                        for col in ("band", "snr", "isDipole", "dipoleLength", "extendedness"):
                            if col in match_src.columns and pd.notna(src_row[col]):
                                val = src_row[col]
                                extra_meta[col] = bool(val) if isinstance(val, (bool, np.bool_)) else (
                                    round(float(val), 3) if isinstance(val, (int, float, np.number)) else str(val)
                                )
                dra_arr, ddec_arr = tangent_plane_offsets(
                    sub_comps["ra"].to_numpy(dtype=float),
                    sub_comps["dec"].to_numpy(dtype=float),
                    ra_c,
                    dec_c,
                )
                comp_offsets = {
                    chr(ord("A") + i): (float(x), float(y))
                    for i, (x, y) in enumerate(zip(dra_arr, ddec_arr, strict=True))
                }
                comp_sky = {
                    chr(ord("A") + i): (float(r_c), float(d_c))
                    for i, (r_c, d_c) in enumerate(
                        zip(
                            sub_comps["ra"].to_numpy(dtype=float),
                            sub_comps["dec"].to_numpy(dtype=float),
                            strict=True,
                        )
                    )
                }
                extra_meta["gaia_n_components"] = int(len(sub_comps))
                extra_meta["gaia_name"] = str(sub_comps.iloc[0].get("name", ""))

        metrics = compute_stamp_metrics(
            triplet,
            component_offsets_arcsec=comp_offsets,
            component_sky_coords=comp_sky,
        )
        title_name = extra_meta.get("gaia_name") or lens_id_str
        band_tag = f" [{extra_meta['band']}]" if "band" in extra_meta else ""
        png_bytes = render_stamp_triplet_png(
            triplet,
            component_offsets_arcsec=comp_offsets,
            component_sky_coords=comp_sky,
            title=f"{title_name}{band_tag} — diaSource {stem}",
            out_path=target_out_dir / f"{target_id}.png",
            p_low=cfg.stamps.stretch_percentile_low,
            p_high=cfg.stamps.stretch_percentile_high,
            dpi=cfg.stamps.render_dpi,
        )
        vec = embedder.embed_png(png_bytes)
        embeddings[target_id] = vec
        triage = triager.triage_stamp(
            target_id,
            png_bytes,
            {
                **extra_meta,
                "peak_snr": round(metrics.peak_snr, 2),
                "dipole_asymmetry": round(metrics.dipole_asymmetry, 3),
                "peak_nearest_component": metrics.peak_nearest_component,
                "peak_offset_from_component_arcsec": round(metrics.peak_offset_from_component_arcsec, 3),
                "peak_dx_arcsec": round(metrics.peak_dx_arcsec, 3),
                "peak_dy_arcsec": round(metrics.peak_dy_arcsec, 3),
            },
        )
        rec = triage.model_dump()
        if bench_vecs:
            rec["max_benchmark_cos_sim"] = round(max(cosine_similarity(vec, bv) for bv in bench_vecs), 4)
        triage_rows.append(rec)

    (target_out_dir / "triage_results.json").write_text(json.dumps(triage_rows, indent=2), encoding="utf-8")
    if embeddings:
        np.savez_compressed(target_out_dir / "stamp_embeddings.npz", **embeddings)
    console.print(f"[green]Triaged {len(triage_rows)} cutout triplets -> {target_out_dir}[/green]")


@app.command("build-dossiers")
def build_dossiers(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    multiplets: Annotated[Path, typer.Option("--multiplets", help="Multiplets Parquet")] = Path(
        "data/raw/gaia_sweep3a_candidates.parquet"
    ),
    triage_dir: Annotated[Path, typer.Option("--triage-dir", help="Triage output dir with PNGs & JSON")] = Path(
        "outputs/triage_sweep3a"
    ),
    fits: Annotated[Path | None, typer.Option("--fits", help="Optional DRW fits Parquet")] = None,
    sources: Annotated[Path | None, typer.Option("--sources", help="Optional Rubin sources Parquet")] = None,
    lens_ids: Annotated[
        str | None, typer.Option("--lens-ids", help="Comma-separated lens_source_id filter")
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", help="Max dossiers when --lens-ids is omitted")] = 5,
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Output Markdown dossier directory")] = Path(
        "outputs/dossiers"
    ),
    tier: Annotated[
        str | None, typer.Option("--tier", help="Optional model_router tier override (low/medium/high)")
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Offline dry-run without API calls")] = False,
) -> None:
    """Synthesize multimodal spectroscopic follow-up dossiers routed via model_router."""
    cfg = load_config(config)
    cfg.ensure_directories()
    mult_df = pd.read_parquet(cfg.resolve_path(multiplets))
    t_dir = cfg.resolve_path(triage_dir)
    t_json_path = t_dir / "triage_results.json"
    if not t_json_path.exists():
        raise typer.BadParameter(f"Missing {t_json_path}. Run triage-stamps first.")
    triage_list = json.loads(t_json_path.read_text(encoding="utf-8"))
    fits_df = pd.read_parquet(cfg.resolve_path(fits)) if (fits and cfg.resolve_path(fits).exists()) else pd.DataFrame()
    src_df = (
        pd.read_parquet(cfg.resolve_path(sources))
        if (sources and cfg.resolve_path(sources).exists())
        else pd.DataFrame()
    )

    by_lens: dict[int, list[dict]] = {}
    for rec in triage_list:
        lid_str = str(rec["target_id"]).split("_")[0]
        if lid_str.isdigit():
            by_lens.setdefault(int(lid_str), []).append(rec)

    if lens_ids:
        selected_ids = [int(x.strip()) for x in lens_ids.split(",") if x.strip()]
    else:
        ranked = sorted(
            by_lens.items(),
            key=lambda kv: max(float(r.get("priority_score", 0.0)) for r in kv[1]),
            reverse=True,
        )
        selected_ids = [lid for lid, _ in ranked[:top_k]]

    target_out = cfg.resolve_path(out_dir)
    target_out.mkdir(parents=True, exist_ok=True)
    router = ModelRouter(cfg.model_router)
    synthesizer = CandidateDossierSynthesizer(cfg.gemini, router=router, dry_run=dry_run or None)

    combined_sections: list[str] = []
    for lid in selected_ids:
        m_sub = mult_df[mult_df["lens_source_id"] == lid]
        if m_sub.empty:
            continue
        m_row = m_sub.iloc[0].to_dict()
        clean_meta = {
            k: (None if pd.isna(v) else (round(float(v), 4) if isinstance(v, (float, np.floating)) else v))
            for k, v in m_row.items()
        }
        t_recs = sorted(
            by_lens.get(lid, []), key=lambda r: float(r.get("priority_score", 0.0)), reverse=True
        )
        best_triage = t_recs[0] if t_recs else {}
        png_bytes: bytes | None = None
        if best_triage:
            png_path = t_dir / f"{best_triage['target_id']}.png"
            if png_path.exists():
                png_bytes = png_path.read_bytes()

        rubin_summary: dict[str, object] = {}
        if not src_df.empty and "lens_source_id" in src_df.columns:
            s_sub = src_df[src_df["lens_source_id"] == lid]
            if not s_sub.empty:
                rubin_summary = {
                    "n_alerts": int(len(s_sub)),
                    "dipole_fraction": round(float(s_sub["isDipole"].fillna(False).mean()), 3)
                    if "isDipole" in s_sub.columns
                    else None,
                    "baseline_days": round(
                        float(s_sub["midpointMjdTai"].max() - s_sub["midpointMjdTai"].min()), 1
                    ),
                    "bands": sorted(s_sub["band"].dropna().astype(str).unique().tolist()),
                }

        drw_summary: dict[str, object] = {}
        if not fits_df.empty and "lens_source_id" in fits_df.columns:
            f_sub = fits_df[fits_df["lens_source_id"] == lid]
            if not f_sub.empty:
                fr = f_sub.iloc[0].to_dict()
                drw_summary = {
                    k: (None if pd.isna(v) else (round(float(v), 3) if isinstance(v, (float, np.floating)) else v))
                    for k, v in fr.items()
                    if k not in ("lens_source_id", "name")
                }

        payload = {
            "gaia_multiplet": clean_meta,
            "rubin_telemetry": rubin_summary,
            "drw_fit": drw_summary or "awaiting_seasonal_epochs",
            "best_stamp_triage": best_triage,
        }
        stage = (
            "escalation_dossier"
            if str(best_triage.get("disposition", "")) == "ESCALATE_HUMAN_REVIEW"
            else "candidate_dossier"
        )
        md = synthesizer.generate_dossier(
            payload,
            stamp_png_bytes=png_bytes,
            stage=stage,
            tier_override=tier,
        )
        name_slug = str(clean_meta.get("name") or lid)
        header = f"## {name_slug} (`{lid}`)\n\n{md.strip()}\n"
        (target_out / f"{lid}_dossier.md").write_text(header, encoding="utf-8")
        combined_sections.append(header)

    combined_path = target_out / "candidate_dossiers.md"
    combined_path.write_text(
        "# Gaia DR4 GravLens × Rubin LSST Follow-Up Dossiers\n\n" + "\n---\n\n".join(combined_sections),
        encoding="utf-8",
    )
    console.print(f"[green]Synthesized {len(combined_sections)} candidate dossiers -> {combined_path}[/green]")


@app.command("fetch-gaia-epochs")
def fetch_gaia_epochs(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    targets_csv: Annotated[
        Path | None, typer.Option("--targets-csv", help="CSV with lens_source_id column")
    ] = Path("configs/priority_physics_targets.csv"),
    multiplets: Annotated[
        Path | None, typer.Option("--multiplets", help="Optional Parquet with lens_source_id column (overrides CSV)")
    ] = None,
    components_out: Annotated[
        Path, typer.Option("--components-out", help="Consolidated priority components Parquet")
    ] = Path("data/raw/gaia_priority_components.parquet"),
    multiplets_out: Annotated[
        Path, typer.Option("--multiplets-out", help="Consolidated priority multiplets Parquet")
    ] = Path("data/raw/gaia_priority_multiplets.parquet"),
    observations_out: Annotated[
        Path, typer.Option("--observations-out", help="Output Gaia DR4 transit observations Parquet")
    ] = Path("data/raw/gaia_priority_observations.parquet"),
) -> None:
    """Fetch Gaia DR4 2014-2020 transit-level epoch photometry for priority GravLens targets."""
    cfg = load_config(config)
    cfg.ensure_directories()
    if multiplets is not None:
        m_in = pd.read_parquet(cfg.resolve_path(multiplets))
        target_ids = sorted(m_in["lens_source_id"].astype("int64").unique().tolist())
    elif targets_csv is not None:
        t_df = pd.read_csv(cfg.resolve_path(targets_csv))
        target_ids = sorted(t_df["lens_source_id"].astype("int64").unique().tolist())
    else:
        raise typer.BadParameter("Provide either --targets-csv or --multiplets.")

    # Assemble local component rows first, fetching any missing lens_source_ids if needed
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    comp_frames = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*components*.parquet"))]
    all_comp = (
        pd.concat(comp_frames, ignore_index=True).drop_duplicates(subset=["lens_source_id", "source_id"])
        if comp_frames
        else pd.DataFrame()
    )
    sub_comp = (
        all_comp[all_comp["lens_source_id"].isin(target_ids)].copy()
        if not all_comp.empty
        else pd.DataFrame()
    )
    comp_path = cfg.resolve_path(components_out)
    mult_path = cfg.resolve_path(multiplets_out)
    obs_path = cfg.resolve_path(observations_out)

    with GaiaGravLensClient(cfg.gaia) as client:
        missing_ids = sorted(set(target_ids) - set(sub_comp["lens_source_id"].unique() if not sub_comp.empty else []))
        if missing_ids:
            from gravlens_rubin.io_gaia import build_gravlens_by_lens_ids_adql

            extra = client.run_adql(build_gravlens_by_lens_ids_adql(missing_ids))
            extra_enriched = client._enrich_components(extra, expand_siblings=True)
            sub_comp = pd.concat([sub_comp, extra_enriched], ignore_index=True).drop_duplicates(
                subset=["lens_source_id", "source_id"]
            )

        comp_path.parent.mkdir(parents=True, exist_ok=True)
        sub_comp.to_parquet(comp_path, index=False)
        mult_df = build_multiplet_summary(
            sub_comp, min_separation_arcsec=0.1, max_separation_arcsec=10.0, filter_transit_splits=True
        )
        mult_df.to_parquet(mult_path, index=False)

        obs_df = client.fetch_observations_batch(target_ids, chunk_size=25, out_path=obs_path)

    console.print(
        f"[green]Fetched {len(obs_df)} Gaia DR4 transit observations across "
        f"{obs_df['lens_source_id'].nunique() if not obs_df.empty else 0}/{len(target_ids)} targets -> {obs_path}[/green]"
    )


@app.command("fit-gaia-epochs")
def fit_gaia_epochs(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    targets_csv: Annotated[
        Path, typer.Option("--targets-csv", help="CSV with target roles and known delays")
    ] = Path("configs/priority_physics_targets.csv"),
    components: Annotated[
        Path, typer.Option("--components", help="Priority components Parquet")
    ] = Path("data/raw/gaia_priority_components.parquet"),
    observations: Annotated[
        Path, typer.Option("--observations", help="Priority Gaia observations Parquet")
    ] = Path("data/raw/gaia_priority_observations.parquet"),
    delay_bound: Annotated[float, typer.Option("--delay-bound", help="Max |delay| scan (days)")] = 600.0,
    bin_width_days: Annotated[
        float, typer.Option("--bin-width-days", help="Gaia transit-group bin width (days)")
    ] = 2.0,
    mad_sigma: Annotated[float, typer.Option("--mad-sigma", help="MAD outlier threshold")] = 4.5,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output Parquet for Gaia epoch DRW fits")
    ] = Path("data/processed/gaia_epoch_time_delay_fits.parquet"),
    plots_dir: Annotated[
        Path, typer.Option("--plots-dir", help="Directory for shifted LC + logL profile PNGs")
    ] = Path("outputs/physics_check/gaia_epochs"),
) -> None:
    """Fit MAD-cleaned JAX tinygp DRW delays to space-resolved 2014-2020 Gaia DR4 G-band transits."""
    cfg = load_config(config)
    cfg.ensure_directories()
    t_df = pd.read_csv(cfg.resolve_path(targets_csv))
    comp_df = pd.read_parquet(cfg.resolve_path(components))
    obs_df = pd.read_parquet(cfg.resolve_path(observations))
    p_dir = cfg.resolve_path(plots_dir)
    p_dir.mkdir(parents=True, exist_ok=True)

    n_steps = int(round(2.0 * delay_bound / 2.0)) + 1  # 2-day coarse grid + continuous L-BFGS-B polish
    fit_rows: list[dict[str, object]] = []

    for row in t_df.itertuples(index=False):
        lid = int(row.lens_source_id)
        name = str(row.name)
        role = str(row.cohort_role)
        known_dt = float(row.known_delay_days) if pd.notna(getattr(row, "known_delay_days", np.nan)) else None
        known_err = (
            float(row.known_delay_err_days) if pd.notna(getattr(row, "known_delay_err_days", np.nan)) else None
        )
        known_conv = str(getattr(row, "known_delay_convention", "") or "")

        raw_lc, var_meta = prepare_gaia_epoch_lightcurve(obs_df, comp_df, lid)
        binned = (
            clean_and_bin_lightcurve(raw_lc, mad_sigma=mad_sigma, bin_width_days=bin_width_days)
            if not raw_lc.empty
            else raw_lc
        )
        n_bin_a = int((binned["component"] == "A").sum()) if not binned.empty else 0
        n_bin_b = int((binned["component"] == "B").sum()) if not binned.empty else 0

        rec: dict[str, object] = {
            "lens_source_id": lid,
            "name": name,
            "cohort_role": role,
            **var_meta,
            "n_binned_a": n_bin_a,
            "n_binned_b": n_bin_b,
            "known_delay_days": known_dt if known_dt is not None else float("nan"),
            "known_delay_err_days": known_err if known_err is not None else float("nan"),
        }

        if n_bin_a < 6 or n_bin_b < 6:
            rec.update(
                {
                    "fit_quality": "SPARSE_GAIA_EPOCHS",
                    "delay_ab_days": float("nan"),
                    "delay_id12_days": float("nan"),
                    "delay_err_days": float("nan"),
                    "tau_days": float("nan"),
                    "flux_ratio_drw": float("nan"),
                    "delta_log_likelihood": float("nan"),
                    "delta_bic": float("nan"),
                    "shifted_overlap_days": 0.0,
                    "pearson_r_shifted": float("nan"),
                }
            )
            fit_rows.append(rec)
            continue

        init_r = float(var_meta.get("mean_g_flux_b", 1.0)) / max(float(var_meta.get("mean_g_flux_a", 1.0)), 1e-3)
        init_r = float(np.clip(init_r, 0.1, 3.0))
        res = fit_resolved_multiband_drw(
            binned,
            delay_min_days=-float(delay_bound),
            delay_max_days=float(delay_bound),
            delay_grid_steps=n_steps,
            tau_min_days=15.0,
            tau_max_days=2500.0,
            microlensing_poly_order=1,
            initial_flux_ratio=init_r,
        )
        overlap_d, corr_r = compute_shifted_overlap_and_corr(binned, res.delay_days)
        id12_sign = int(var_meta.get("ab_to_id12_sign", 1))
        delay_id12 = float(res.delay_days * id12_sign)

        if overlap_d < 120.0:
            quality = "SHORT_OVERLAP"
        elif not res.is_interior_optimum:
            quality = "BOUNDARY_HIT"
        else:
            quality = "CONVERGED"

        render_gaia_epoch_delay_panel(
            binned_lc=binned,
            fit_res=res,
            lens_source_id=lid,
            name=name,
            cohort_role=role,
            ab_to_id12_sign=id12_sign,
            minvar=float(var_meta.get("minvar", float("nan"))),
            dlogvar=float(var_meta.get("dlogvar", float("nan"))),
            known_delay_days=known_dt,
            known_delay_err_days=known_err,
            known_delay_convention=known_conv,
            out_path=p_dir / f"{lid}_gaia_drw.png",
        )

        rec.update(
            {
                "fit_quality": quality,
                "delay_ab_days": float(res.delay_days),
                "delay_id12_days": delay_id12,
                "delay_err_days": float(res.delay_err_days),
                "tau_days": float(res.tau_days),
                "flux_ratio_drw": float(res.flux_ratio),
                "delta_log_likelihood": float(res.delta_log_likelihood),
                "delta_bic": float(res.delta_bic),
                "is_interior_optimum": bool(res.is_interior_optimum),
                "hit_delay_bound": bool(res.hit_delay_bound),
                "hit_tau_bound": bool(res.hit_tau_bound),
                "shifted_overlap_days": float(overlap_d),
                "pearson_r_shifted": float(corr_r),
            }
        )
        fit_rows.append(rec)

    out_df = pd.DataFrame(fit_rows)
    out_path = cfg.resolve_path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    tbl = Table(title="Gaia DR4 2014–2020 Space-Resolved Epoch DRW Time-Delay Fits")
    for col in ("name", "n_binned_a", "n_binned_b", "minvar", "dlogvar", "delay_ab_days", "delay_id12_days", "delay_err_days", "delta_bic", "pearson_r_shifted", "fit_quality"):
        tbl.add_column(col)
    for r in fit_rows:
        tbl.add_row(
            str(r["name"]),
            str(r["n_binned_a"]),
            str(r["n_binned_b"]),
            f"{float(r.get('minvar', np.nan)):.3f}",
            f"{float(r.get('dlogvar', np.nan)):.3f}",
            f"{float(r.get('delay_ab_days', np.nan)):+.1f}",
            f"{float(r.get('delay_id12_days', np.nan)):+.1f}",
            f"{float(r.get('delay_err_days', np.nan)):.1f}",
            f"{float(r.get('delta_bic', np.nan)):+.2f}",
            f"{float(r.get('pearson_r_shifted', np.nan)):+.2f}",
            str(r["fit_quality"]),
        )
    console.print(tbl)
    console.print(f"[green]Saved {len(out_df)} Gaia epoch DRW fits -> {out_path}[/green]")


@app.command("fetch-legacy-dr10")
def fetch_legacy_dr10(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    multiplets: Annotated[
        Path, typer.Option("--multiplets", help="Priority multiplets Parquet")
    ] = Path("data/raw/gaia_priority_multiplets.parquet"),
    tractor_out: Annotated[
        Path, typer.Option("--tractor-out", help="Output Legacy DR10 Tractor Parquet")
    ] = Path("data/raw/legacy_dr10_tractor.parquet"),
    cutouts_dir: Annotated[
        Path, typer.Option("--cutouts-dir", help="Output directory for Legacy DR10 FITS cutouts")
    ] = Path("data/raw/legacy_dr10_cutouts"),
    pixscale: Annotated[float, typer.Option("--pixscale", help="Cutout pixel scale (arcsec/pix)")] = 0.20,
    size_pix: Annotated[int, typer.Option("--size-pix", help="Cutout width in pixels")] = 60,
    tractor_only: Annotated[
        bool, typer.Option("--tractor-only", help="Fast parallel Tractor/unWISE screening without FITS cutouts")
    ] = False,
) -> None:
    """Fetch DESI Legacy Survey DR10 Tractor catalogs and coadd/model/residual FITS cutouts."""
    from concurrent.futures import ThreadPoolExecutor

    cfg = load_config(config)
    cfg.ensure_directories()
    mult_df = pd.read_parquet(cfg.resolve_path(multiplets))
    c_dir = cfg.resolve_path(cutouts_dir)
    if not tractor_only:
        c_dir.mkdir(parents=True, exist_ok=True)
    t_path = cfg.resolve_path(tractor_out)

    tractor_frames: list[pd.DataFrame] = []
    n_cutouts = 0
    if tractor_only:
        def _fetch_one(r_tup: tuple[int, float, float]) -> pd.DataFrame:
            lid_i, ra_i, dec_i = r_tup
            with LegacySurveyDR10Client(timeout_seconds=25.0) as sub_client:
                return sub_client.fetch_tractor_box(ra_i, dec_i, half_size_arcsec=8.0, lens_source_id=lid_i)

        tasks = [
            (int(r.lens_source_id), 0.5 * (float(r.ra_a) + float(r.ra_b)), 0.5 * (float(r.dec_a) + float(r.dec_b)))
            for r in mult_df.itertuples(index=False)
        ]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for t_df in pool.map(_fetch_one, tasks):
                if not t_df.empty:
                    tractor_frames.append(t_df)
    else:
        with LegacySurveyDR10Client() as client:
            for row in mult_df.itertuples(index=False):
                lid = int(row.lens_source_id)
                ra_mid = 0.5 * (float(row.ra_a) + float(row.ra_b))
                dec_mid = 0.5 * (float(row.dec_a) + float(row.dec_b))
                t_df = client.fetch_tractor_box(ra_mid, dec_mid, half_size_arcsec=8.0, lens_source_id=lid)
                if not t_df.empty:
                    tractor_frames.append(t_df)
                for layer in ("ls-dr10", "ls-dr10-model", "ls-dr10-resid"):
                    raw_fits = client.fetch_cutout_fits(
                        ra_mid, dec_mid, layer=layer, pixscale_arcsec=pixscale, size_pix=size_pix
                    )
                    if raw_fits and len(raw_fits) > 500:
                        (c_dir / f"{lid}_{layer}.fits").write_bytes(raw_fits)
                        n_cutouts += 1

    all_tractor = pd.concat(tractor_frames, ignore_index=True) if tractor_frames else pd.DataFrame()
    t_path.parent.mkdir(parents=True, exist_ok=True)
    all_tractor.to_parquet(t_path, index=False)
    console.print(
        f"[green]Fetched {len(all_tractor)} Tractor sources and {n_cutouts} DR10 FITS cutouts -> {c_dir}[/green]"
    )


@app.command("analyze-legacy-dr10")
def analyze_legacy_dr10(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    targets_csv: Annotated[
        Path, typer.Option("--targets-csv", help="Priority target manifest CSV")
    ] = Path("configs/priority_physics_targets.csv"),
    multiplets: Annotated[
        Path, typer.Option("--multiplets", help="Priority multiplets Parquet")
    ] = Path("data/raw/gaia_priority_multiplets.parquet"),
    tractor: Annotated[
        Path, typer.Option("--tractor", help="Legacy DR10 Tractor Parquet")
    ] = Path("data/raw/legacy_dr10_tractor.parquet"),
    cutouts_dir: Annotated[
        Path, typer.Option("--cutouts-dir", help="Directory containing Legacy DR10 FITS cutouts")
    ] = Path("data/raw/legacy_dr10_cutouts"),
    pixscale: Annotated[float, typer.Option("--pixscale", help="Cutout pixel scale (arcsec/pix)")] = 0.20,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output Legacy DR10 physics summary Parquet")
    ] = Path("data/processed/legacy_dr10_summary.parquet"),
    plots_dir: Annotated[
        Path, typer.Option("--plots-dir", help="Output directory for 3-panel DR10 PNGs")
    ] = Path("outputs/physics_check/legacy_dr10"),
) -> None:
    """Analyze Legacy Survey DR10 Tractor morphology, WISE AGN colors, and red deflector residuals."""
    cfg = load_config(config)
    cfg.ensure_directories()
    mult_df = pd.read_parquet(cfg.resolve_path(multiplets))
    t_csv_path = cfg.resolve_path(targets_csv)
    if t_csv_path.exists():
        manifest_df = pd.read_csv(t_csv_path)
        merged = mult_df.merge(manifest_df[["lens_source_id", "cohort_role"]], on="lens_source_id", how="left")
    else:
        merged = mult_df.copy()
        merged["cohort_role"] = np.nan
    merged["cohort_role"] = merged["cohort_role"].fillna(
        merged["quad_morphology"] if "quad_morphology" in merged.columns else "Sweep Candidate"
    )
    tractor_df = pd.read_parquet(cfg.resolve_path(tractor)) if cfg.resolve_path(tractor).exists() else pd.DataFrame()
    c_dir = cfg.resolve_path(cutouts_dir)
    p_dir = cfg.resolve_path(plots_dir)
    p_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []

    for row in merged.itertuples(index=False):
        lid = int(row.lens_source_id)
        name = str(row.name)
        ra_a, dec_a = float(row.ra_a), float(row.dec_a)
        ra_b, dec_b = float(row.ra_b), float(row.dec_b)

        sub_t = (
            tractor_df[tractor_df["lens_source_id"] == lid].copy()
            if (not tractor_df.empty and "lens_source_id" in tractor_df.columns)
            else pd.DataFrame()
        )
        coadd_f = c_dir / f"{lid}_ls-dr10.fits"
        model_f = c_dir / f"{lid}_ls-dr10-model.fits"
        resid_f = c_dir / f"{lid}_ls-dr10-resid.fits"

        coadd_b, wcs_c = unpack_cutout_fits_bytes(coadd_f.read_bytes()) if coadd_f.exists() else ({}, None)
        model_b, _ = unpack_cutout_fits_bytes(model_f.read_bytes()) if model_f.exists() else ({}, None)
        resid_b, wcs_r = unpack_cutout_fits_bytes(resid_f.read_bytes()) if resid_f.exists() else ({}, None)
        wcs_2d = wcs_r or wcs_c

        s = summarize_legacy_system(
            sub_t,
            lens_source_id=lid,
            name=name,
            ra_a=ra_a,
            dec_a=dec_a,
            ra_b=ra_b,
            dec_b=dec_b,
            resid_bands=resid_b,
            wcs_2d=wcs_2d,
            pixscale_arcsec=pixscale,
        )
        s["cohort_role"] = str(row.cohort_role)
        summaries.append(s)

        if coadd_b:
            extra_c: list[tuple[str, float, float]] = []
            for lbl_x, rc_col, dc_col in (("C", "ra_c", "dec_c"), ("D", "ra_d", "dec_d")):
                rc_val = getattr(row, rc_col, np.nan)
                dc_val = getattr(row, dc_col, np.nan)
                if pd.notna(rc_val) and pd.notna(dc_val):
                    extra_c.append((lbl_x, float(rc_val), float(dc_val)))
            render_legacy_dr10_panel(
                coadd_bands=coadd_b,
                model_bands=model_b,
                resid_bands=resid_b,
                wcs_2d=wcs_2d,
                tractor_df=sub_t,
                summary=s,
                ra_a=ra_a,
                dec_a=dec_a,
                ra_b=ra_b,
                dec_b=dec_b,
                out_path=p_dir / f"{lid}_dr10.png",
                pixscale_arcsec=pixscale,
                extra_components=extra_c or None,
            )

    out_df = pd.DataFrame(summaries)
    out_path = cfg.resolve_path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    tbl = Table(title="DESI Legacy Survey DR10 Deflector, Color & WISE AGN Audit")
    for col in ("name", "type_a", "type_b", "g_minus_r_a", "g_minus_r_b", "w1_minus_w2_vega", "has_third_inter_source", "inter_resid_red_snr", "legacy_verdict"):
        tbl.add_column(col)
    for s in summaries:
        tbl.add_row(
            str(s["name"]),
            str(s["type_a"]),
            str(s["type_b"]),
            f"{float(s.get('g_minus_r_a', np.nan)):.2f}",
            f"{float(s.get('g_minus_r_b', np.nan)):.2f}",
            f"{float(s.get('w1_minus_w2_vega', np.nan)):.2f}",
            str(s["has_third_inter_source"]),
            f"{float(s.get('inter_resid_red_snr', np.nan)):+.1f}",
            str(s["legacy_verdict"]),
        )
    console.print(tbl)
    console.print(f"[green]Saved {len(out_df)} Legacy Survey DR10 summaries -> {out_path}[/green]")


@app.command("fit-joint-12yr")
def fit_joint_12yr(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    targets_csv: Annotated[
        Path | None, typer.Option("--targets-csv", help="Priority target manifest CSV")
    ] = Path("configs/priority_physics_targets.csv"),
    multiplets: Annotated[
        Path | None, typer.Option("--multiplets", help="Optional multiplets Parquet (overrides --targets-csv)")
    ] = None,
    components: Annotated[
        Path, typer.Option("--components", help="Priority Gaia components Parquet")
    ] = Path("data/raw/gaia_priority_components.parquet"),
    observations: Annotated[
        Path, typer.Option("--observations", help="Priority Gaia observations Parquet")
    ] = Path("data/raw/gaia_priority_observations.parquet"),
    delay_bound: Annotated[float, typer.Option("--delay-bound", help="Max |delay| scan (days)")] = 600.0,
    lc_out: Annotated[
        Path, typer.Option("--lc-out", help="Output Parquet for unified 12-yr light curves")
    ] = Path("data/processed/joint_12yr_lightcurves.parquet"),
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output Parquet for 12-yr microlensed GP fits")
    ] = Path("data/processed/joint_12yr_microlensed_fits.parquet"),
    plots_dir: Annotated[
        Path, typer.Option("--plots-dir", help="Output directory for 3-panel 12-yr diagnostic PNGs")
    ] = Path("outputs/physics_check/joint_12yr"),
) -> None:
    """Fit Joint 12-Year (2014-2026) Gaia DR4 G + Rubin ugrizy light curves with Matérn-5/2 microlensing GP."""
    cfg = load_config(config)
    cfg.ensure_directories()
    if multiplets is not None:
        m_df = pd.read_parquet(cfg.resolve_path(multiplets))
        t_df = pd.DataFrame(
            {
                "lens_source_id": m_df["lens_source_id"],
                "name": m_df["name"],
                "cohort_role": m_df["quad_morphology"] if "quad_morphology" in m_df.columns else "Sweep Candidate",
                "known_delay_days": np.nan,
                "known_delay_err_days": np.nan,
                "known_delay_convention": "",
            }
        )
    elif targets_csv is not None:
        t_df = pd.read_csv(cfg.resolve_path(targets_csv))
    else:
        raise typer.BadParameter("Provide either --targets-csv or --multiplets.")
    comp_df = pd.read_parquet(cfg.resolve_path(components))
    gaia_obs_df = pd.read_parquet(cfg.resolve_path(observations))

    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    src_files = sorted(raw_dir.glob("rubin*_sources.parquet"))
    fp_files = [
        p
        for p in sorted(raw_dir.glob("rubin*.parquet"))
        if ("_fp.parquet" in p.name or "forced_phot" in p.name)
    ]
    rubin_src_df = (
        pd.concat([pd.read_parquet(p) for p in src_files], ignore_index=True).drop_duplicates(
            subset=["lens_source_id", "diaSourceId"]
        )
        if src_files
        else pd.DataFrame()
    )
    rubin_fp_df = (
        pd.concat([pd.read_parquet(p) for p in fp_files], ignore_index=True).drop_duplicates(
            subset=["lens_source_id", "diaObjectId", "midpointMjdTai", "band"]
        )
        if fp_files
        else pd.DataFrame()
    )

    p_dir = cfg.resolve_path(plots_dir)
    p_dir.mkdir(parents=True, exist_ok=True)
    n_steps = int(round(2.0 * delay_bound / 2.0)) + 1

    all_lcs: list[pd.DataFrame] = []
    fit_rows: list[dict[str, object]] = []

    for row in t_df.itertuples(index=False):
        lid = int(row.lens_source_id)
        name = str(row.name)
        role = str(row.cohort_role)
        known_dt = float(row.known_delay_days) if pd.notna(getattr(row, "known_delay_days", np.nan)) else None
        known_err = (
            float(row.known_delay_err_days) if pd.notna(getattr(row, "known_delay_err_days", np.nan)) else None
        )
        known_conv = str(getattr(row, "known_delay_convention", "") or "")

        joint_lc, meta = build_joint_gaia_rubin_lightcurve(
            lens_source_id=lid,
            gaia_obs_df=gaia_obs_df,
            comp_df=comp_df,
            rubin_sources_df=rubin_src_df,
            rubin_fp_df=rubin_fp_df,
            match_radius_arcsec=cfg.astrometry.component_match_radius_arcsec,
        )
        if not joint_lc.empty:
            lc_tag = joint_lc.copy()
            lc_tag.insert(0, "lens_source_id", lid)
            all_lcs.append(lc_tag)

        n_tot_a = int((joint_lc["component"] == "A").sum()) if not joint_lc.empty else 0
        n_tot_b = int((joint_lc["component"] == "B").sum()) if not joint_lc.empty else 0
        if n_tot_a < 6 or n_tot_b < 6:
            continue

        init_r = float(meta.get("mean_g_flux_b", 1.0)) / max(float(meta.get("mean_g_flux_a", 1.0)), 1e-3)
        init_r = float(np.clip(init_r, 0.1, 3.0))

        static_res = fit_resolved_multiband_drw(
            joint_lc,
            delay_min_days=-float(delay_bound),
            delay_max_days=float(delay_bound),
            delay_grid_steps=n_steps,
            tau_min_days=15.0,
            tau_max_days=2500.0,
            microlensing_poly_order=1,
            initial_flux_ratio=init_r,
        )
        micro_res = fit_microlensed_multiband_drw(
            joint_lc,
            delay_min_days=-float(delay_bound),
            delay_max_days=float(delay_bound),
            delay_grid_steps=n_steps,
            tau_min_days=15.0,
            tau_max_days=2500.0,
            tau_micro_min_days=220.0,
            tau_micro_max_days=3000.0,
            microlensing_poly_order=1,
            initial_flux_ratio=init_r,
        )

        # Exact nested Schwarz parameter count difference: both M1 and M2 include linear drift
        # (microlensing_poly_order=1) under REML, so M2 strictly nests M1 with delta_k = 2
        # (sigma_micro, tau_micro).
        delta_k_m2_vs_m1 = 2
        micro_bic_vs_m1 = float(
            2.0 * (micro_res.log_likelihood_lensed - static_res.log_likelihood_lensed)
            - float(delta_k_m2_vs_m1) * np.log(len(joint_lc))
        )
        use_m2 = bool(micro_bic_vs_m1 > 0.0)
        chosen_res = micro_res if use_m2 else static_res
        best_model = "M2_MICROLENSED" if use_m2 else "M1_STATIC_DRW"
        best_bic = float(chosen_res.delta_bic)

        gaia_sub = joint_lc[joint_lc["band"] == "Gaia_G"]
        overlap_d, corr_r = compute_shifted_overlap_and_corr(
            gaia_sub if not gaia_sub.empty else joint_lc, chosen_res.delay_days
        )
        id12_sign = int(meta.get("ab_to_id12_sign", 1))
        if overlap_d < 120.0:
            quality = "SHORT_OVERLAP"
        elif not chosen_res.is_interior_optimum:
            quality = "BOUNDARY_HIT"
        else:
            quality = "CONVERGED"

        render_joint_microlensing_panel(
            joint_lc=joint_lc,
            micro_res=micro_res,
            static_res=static_res,
            lens_source_id=lid,
            name=name,
            cohort_role=role,
            ab_to_id12_sign=id12_sign,
            known_delay_days=known_dt,
            known_delay_err_days=known_err,
            known_delay_convention=known_conv,
            out_path=p_dir / f"{lid}_joint12yr.png",
        )

        fit_rows.append(
            {
                "lens_source_id": lid,
                "name": name,
                "cohort_role": role,
                "n_gaia_a": int(meta["n_gaia_a"]),
                "n_gaia_b": int(meta["n_gaia_b"]),
                "n_rubin_a": int(meta["n_rubin_a"]),
                "n_rubin_b": int(meta["n_rubin_b"]),
                "rubin_bands": str(meta["rubin_bands"]),
                "total_baseline_years": float(meta["total_baseline_years"]),
                "best_model": best_model,
                "micro_bic_vs_static": micro_bic_vs_m1,
                "best_delay_ab_days": float(chosen_res.delay_days),
                "best_delay_err_days": float(chosen_res.delay_err_days),
                "best_delta_bic": best_bic,
                "static_delay_ab_days": float(static_res.delay_days),
                "static_delta_ll": float(static_res.delta_log_likelihood),
                "static_delta_bic": float(static_res.delta_bic),
                "delay_ab_days": float(micro_res.delay_days),
                "delay_id12_days": float(chosen_res.delay_days * id12_sign),
                "delay_err_days": float(micro_res.delay_err_days),
                "known_delay_days": known_dt if known_dt is not None else float("nan"),
                "tau_drw_days": float(chosen_res.tau_days),
                "flux_ratio_ba": float(chosen_res.flux_ratio),
                "sigma_micro": float(micro_res.sigma_micro),
                "tau_micro_days": float(micro_res.tau_micro_days),
                "delta_log_likelihood": float(micro_res.delta_log_likelihood),
                "delta_bic": float(micro_res.delta_bic),
                "bic_gain_vs_static": float(micro_res.delta_bic - static_res.delta_bic),
                "pearson_r_gaia": float(corr_r),
                "fit_quality": quality,
            }
        )

    lc_path = cfg.resolve_path(lc_out)
    lc_path.parent.mkdir(parents=True, exist_ok=True)
    if all_lcs:
        pd.concat(all_lcs, ignore_index=True).to_parquet(lc_path, index=False)

    out_df = pd.DataFrame(fit_rows)
    out_path = cfg.resolve_path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    tbl = Table(title="Joint 12-Year Gaia DR4 + Rubin LSST Microlensed DRW GP Fits")
    for col in (
        "name",
        "total_baseline_years",
        "best_model",
        "best_delay_ab_days",
        "best_delay_err_days",
        "sigma_micro",
        "static_delta_bic",
        "delta_bic",
        "best_delta_bic",
        "fit_quality",
    ):
        tbl.add_column(col)
    for r in fit_rows:
        tbl.add_row(
            str(r["name"]),
            f"{float(r['total_baseline_years']):.1f}",
            str(r["best_model"]),
            f"{float(r['best_delay_ab_days']):+.1f}",
            f"{float(r['best_delay_err_days']):.1f}",
            f"{float(r['sigma_micro']):.2f}",
            f"{float(r['static_delta_bic']):+.1f}",
            f"{float(r['delta_bic']):+.1f}",
            f"{float(r['best_delta_bic']):+.1f}",
            str(r["fit_quality"]),
        )
    console.print(tbl)
    console.print(f"[green]Saved {len(out_df)} joint 12-year microlensed GP fits -> {out_path}[/green]")


@app.command("fit-quad-systems")
def fit_quad_systems(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    manifest_csv: Annotated[
        Path, typer.Option("--manifest", help="Quadruple lens manifest CSV")
    ] = Path("configs/southern_quads_manifest.csv"),
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output Parquet for joint N-image GP + SIE Fermat fits")
    ] = Path("data/processed/quad_multi_image_sie_fits.parquet"),
    plots_dir: Annotated[
        Path, typer.Option("--plots-dir", help="Output directory for 3-panel Quad SIE+GP figures")
    ] = Path("outputs/physics_check/quad_sie_gp"),
) -> None:
    """Fit simultaneous N-image (A+B+C+D) microlensed DRW GPs and SIE+shear Fermat models on quads."""
    cfg = load_config(config)
    cfg.ensure_directories()
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    manifest = pd.read_csv(cfg.resolve_path(manifest_csv))

    comp_files = sorted(raw_dir.glob("gaia*_components.parquet"))
    obs_files = sorted(raw_dir.glob("gaia*_observations.parquet"))
    src_files = sorted(raw_dir.glob("rubin*_sources.parquet"))
    fp_files = [
        p for p in sorted(raw_dir.glob("rubin*.parquet")) if ("_fp.parquet" in p.name or "forced_phot" in p.name)
    ]

    comp_df = (
        pd.concat([pd.read_parquet(p) for p in comp_files], ignore_index=True).drop_duplicates(
            subset=["lens_source_id", "source_id"]
        )
        if comp_files
        else pd.DataFrame()
    )
    obs_df = (
        pd.concat([pd.read_parquet(p) for p in obs_files], ignore_index=True).drop_duplicates(
            subset=["lens_source_id", "source_id", "observation_id"]
        )
        if obs_files
        else pd.DataFrame()
    )
    rubin_src_df = (
        pd.concat([pd.read_parquet(p) for p in src_files], ignore_index=True).drop_duplicates(
            subset=["lens_source_id", "diaSourceId"]
        )
        if src_files
        else pd.DataFrame()
    )
    rubin_fp_df = (
        pd.concat([pd.read_parquet(p) for p in fp_files], ignore_index=True).drop_duplicates(
            subset=["lens_source_id", "diaObjectId", "midpointMjdTai", "band"]
        )
        if fp_files
        else pd.DataFrame()
    )

    p_dir = cfg.resolve_path(plots_dir)
    p_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for row in manifest.itertuples(index=False):
        lid = int(row.lens_source_id)
        name = str(row.name)
        known_label = str(row.known_label)
        z_d = float(row.z_lens) if pd.notna(getattr(row, "z_lens", np.nan)) else None
        z_s = float(row.z_source) if pd.notna(getattr(row, "z_source", np.nan)) else None
        d_bound = float(row.delay_bound_days) if pd.notna(getattr(row, "delay_bound_days", np.nan)) else 180.0

        quad_lc, astrom_df = build_multi_image_quad_lightcurve(
            lens_source_id=lid,
            gaia_obs_df=obs_df,
            comp_df=comp_df,
            rubin_sources_df=rubin_src_df,
            rubin_fp_df=rubin_fp_df,
            max_images=4,
        )
        if len(astrom_df) < 3 or quad_lc.empty:
            continue

        lens_prior: tuple[float, float] | None = None
        if pd.notna(getattr(row, "ra_lens_deg", np.nan)) and pd.notna(getattr(row, "dec_lens_deg", np.nan)):
            lx, ly = tangent_plane_offsets(
                np.array([float(row.ra_lens_deg)]),
                np.array([float(row.dec_lens_deg)]),
                float(astrom_df["ra_ref"].iloc[0]),
                float(astrom_df["dec_ref"].iloc[0]),
            )
            lens_prior = (float(lx[0]), float(ly[0]))

        sie_res = fit_sie_shear_astrometry(
            astrom_df["x_arcsec"].to_numpy(dtype=float),
            astrom_df["y_arcsec"].to_numpy(dtype=float),
            image_labels=tuple(astrom_df["label"].astype(str).tolist()),
            image_fluxes=astrom_df["g_flux"].to_numpy(dtype=float),
            lens_pos_prior_arcsec=lens_prior,
            lens_pos_sigma_arcsec=0.08 if lens_prior is not None else 0.30,
            z_lens=z_d,
            z_source=z_s,
            h0_fiducial=70.0,
        )

        f0 = max(float(astrom_df["g_flux"].iloc[0]), 1e-3)
        init_ratios = {
            str(r_c.label): float(r_c.g_flux) / f0
            for r_c in astrom_df.iloc[1:].itertuples(index=False)
            if pd.notna(r_c.g_flux)
        }
        grid_steps = max(int(round(d_bound * 2.0)) + 1, 181)
        gp_res = fit_multi_image_quad_drw(
            quad_lc,
            delay_min_days=-d_bound,
            delay_max_days=d_bound,
            delay_grid_steps=grid_steps,
            initial_flux_ratios=init_ratios,
            min_epochs_per_image=4,
        )

        render_quad_fermat_and_gp_panel(
            quad_lc=quad_lc,
            gp_res=gp_res,
            sie_res=sie_res,
            lens_source_id=lid,
            name=name,
            known_label=known_label,
            out_path=p_dir / f"{lid}_quad_sie_gp.png",
        )

        # Evaluate H0 on the highest-SNR non-zero delay pair when (z_d, z_s) are available
        best_h0, best_h0_err, h0_pair = float("nan"), float("nan"), ""
        if z_d is not None and z_s is not None:
            best_snr = 0.0
            for pk, dt_val in gp_res.delays_vs_a_days.items():
                dt_err = gp_res.delay_errs_vs_a_days.get(pk, float("nan"))
                dphi = sie_res.delta_fermat_vs_a_arcsec2.get(pk, float("nan"))
                if np.isfinite(dt_err) and dt_err > 0 and abs(dt_val) >= 3.0 and abs(dt_val) / dt_err > best_snr:
                    h0_try, h0_e_try = infer_h0_from_delay(dt_val, dt_err, dphi, z_d, z_s)
                    if np.isfinite(h0_try) and 20.0 <= h0_try <= 180.0:
                        best_snr = abs(dt_val) / dt_err
                        best_h0, best_h0_err, h0_pair = h0_try, h0_e_try, pk

        rows.append(
            {
                "lens_source_id": lid,
                "name": name,
                "known_label": known_label,
                "n_images_sie": len(sie_res.image_labels),
                "n_images_gp": len(gp_res.image_labels),
                "parities": ",".join(f"{lbl}:{p[:3]}" for lbl, p in zip(sie_res.image_labels, sie_res.parities, strict=True)),
                "theta_e_arcsec": sie_res.params.theta_e_arcsec,
                "axis_ratio_q": sie_res.params.axis_ratio_q,
                "shear_amp": sie_res.params.shear_amp,
                "astrom_rms_mas": sie_res.astrometric_rms_mas,
                "best_gp_model": gp_res.best_model,
                "dt_ab_days": gp_res.delays_vs_a_days.get("AB", float("nan")),
                "dt_ab_err": gp_res.delay_errs_vs_a_days.get("AB", float("nan")),
                "sie_dt_ab_days": sie_res.predicted_delays_vs_a_days.get("AB", float("nan")),
                "dt_ac_days": gp_res.delays_vs_a_days.get("AC", float("nan")),
                "dt_ac_err": gp_res.delay_errs_vs_a_days.get("AC", float("nan")),
                "sie_dt_ac_days": sie_res.predicted_delays_vs_a_days.get("AC", float("nan")),
                "dt_ad_days": gp_res.delays_vs_a_days.get("AD", float("nan")),
                "dt_ad_err": gp_res.delay_errs_vs_a_days.get("AD", float("nan")),
                "sie_dt_ad_days": sie_res.predicted_delays_vs_a_days.get("AD", float("nan")),
                "static_delta_bic": gp_res.static_delta_bic,
                "micro_delta_bic": gp_res.micro_delta_bic,
                "best_delta_bic": gp_res.delta_bic,
                "h0_pair": h0_pair,
                "h0_kms_mpc": best_h0,
                "h0_err_kms_mpc": best_h0_err,
            }
        )

    out_df = pd.DataFrame(rows)
    out_path = cfg.resolve_path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    tbl = Table(title="Joint N-Image (A+B+C+D) Quad GP + SIE+Shear Fermat Lens Models")
    for col in (
        "known_label",
        "n_images_gp",
        "theta_e_arcsec",
        "astrom_rms_mas",
        "best_gp_model",
        "dt_ab_days",
        "dt_ac_days",
        "dt_ad_days",
        "best_delta_bic",
    ):
        tbl.add_column(col)
    def _fmt_dt(row_dict: dict[str, object], k_val: str, k_err: str) -> str:
        v, e = float(row_dict[k_val]), float(row_dict[k_err])
        return f"{v:+.1f}±{e:.1f}" if np.isfinite(v) else "—"

    for r in rows:
        tbl.add_row(
            str(r["known_label"]),
            f"{r['n_images_gp']}/{r['n_images_sie']}",
            f"{float(r['theta_e_arcsec']):.2f}''",
            f"{float(r['astrom_rms_mas']):.1f}",
            str(r["best_gp_model"]).replace("_QUAD", ""),
            _fmt_dt(r, "dt_ab_days", "dt_ab_err"),
            _fmt_dt(r, "dt_ac_days", "dt_ac_err"),
            _fmt_dt(r, "dt_ad_days", "dt_ad_err"),
            f"{float(r['best_delta_bic']):+.1f}",
        )
    console.print(tbl)
    console.print(f"[green]Saved {len(out_df)} joint N-image quad + SIE fits -> {out_path}[/green]")


@app.command("fetch-zero-pm-doubles")
def fetch_zero_pm_doubles(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    limit_per_prong: Annotated[int, typer.Option("--limit", help="Max TAP rows per B-tree prong")] = 4500,
    min_sep: Annotated[float, typer.Option("--min-sep", help="Minimum A-B separation (arcsec)")] = 0.40,
    max_sep: Annotated[float, typer.Option("--max-sep", help="Maximum A-B separation (arcsec)")] = 2.50,
    max_delta_g: Annotated[float, typer.Option("--max-delta-g", help="Max |G_B - G_A| mag")] = 2.00,
    min_both_std: Annotated[float, typer.Option("--min-both-std", help="Min g_mag_std on both A & B in Prong 7A")] = 0.048,
    components_out: Annotated[
        Path, typer.Option("--components-out", help="Output components Parquet")
    ] = Path("data/raw/gaia_sweep7_components.parquet"),
    multiplets_out: Annotated[
        Path, typer.Option("--multiplets-out", help="Output multiplets Parquet")
    ] = Path("data/raw/gaia_sweep7_multiplets.parquet"),
) -> None:
    """Sweep #7: Fetch all-South extragalactic zero-PM compact doubles (scored + unscored dual-variable)."""
    cfg = load_config(config)
    cfg.ensure_directories()
    comp_path = cfg.resolve_path(components_out)
    mult_path = cfg.resolve_path(multiplets_out)
    with GaiaGravLensClient(cfg.gaia) as client:
        comp_df, mult_df = client.fetch_zero_pm_double_candidates(
            limit_per_prong=limit_per_prong,
            min_sep_arcsec=min_sep,
            max_sep_arcsec=max_sep,
            max_delta_g_mag=max_delta_g,
            min_both_g_mag_std=min_both_std,
            filter_zero_pm=True,
            components_out=comp_path,
            multiplets_out=mult_path,
        )
    console.print(
        f"[green]Sweep #7 zero-PM compact doubles: {len(mult_df)} multiplets ({len(comp_df)} components) -> {mult_path}[/green]"
    )


@app.command("fetch-dr10-env120")
def fetch_dr10_env120(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    manifest_csv: Annotated[
        Path, typer.Option("--manifest", help="Time-delay cosmology manifest CSV")
    ] = Path("configs/time_delay_cosmology_manifest.csv"),
    env_cache: Annotated[
        Path, typer.Option("--env-cache", help="Output 120'' Legacy DR10 Tractor catalog Parquet")
    ] = Path("data/raw/legacy_dr10_env120_tractor.parquet"),
) -> None:
    """Fetch 244''x244'' DESI Legacy Survey DR10 Tractor catalogs for target lenses and 16 control fields."""
    cfg = load_config(config)
    cfg.ensure_directories()
    manifest = pd.read_csv(cfg.resolve_path(manifest_csv))
    sightlines: list[dict[str, object]] = [
        {
            "lens_source_id": int(r.lens_source_id),
            "name": str(r.known_label),
            "ra_deg": float(r.ra_lens_deg),
            "dec_deg": float(r.dec_lens_deg),
            "is_control": False,
        }
        for r in manifest.itertuples(index=False)
    ] + [
        {
            "lens_source_id": int(cid),
            "name": str(cname),
            "ra_deg": float(cra),
            "dec_deg": float(cdec),
            "is_control": True,
        }
        for cid, cname, cra, cdec in DEFAULT_CONTROL_SIGHTLINES
    ]
    cache_path = cfg.resolve_path(env_cache)
    existing_frames: list[pd.DataFrame] = []
    cached_ids: set[int] = set()
    if cache_path.exists():
        old_df = pd.read_parquet(cache_path)
        if not old_df.empty and "lens_source_id" in old_df.columns:
            existing_frames.append(old_df)
            cached_ids = set(old_df["lens_source_id"].astype(int).unique().tolist())
    missing_sightlines = [s for s in sightlines if int(s["lens_source_id"]) not in cached_ids]
    if missing_sightlines:
        tractor_by_id = fetch_environment_tractor_boxes(missing_sightlines, half_size_arcsec=122.0, timeout_seconds=25.0)
        existing_frames.extend([df for df in tractor_by_id.values() if not df.empty])
    if not existing_frames:
        raise typer.Exit(code=1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    merged = pd.concat(existing_frames, ignore_index=True)
    merged.to_parquet(cache_path, index=False)
    n_covered = int(merged["lens_source_id"].nunique())
    console.print(
        f"[green]Cached {len(merged)} Tractor sources across {n_covered}/{len(sightlines)} sightlines -> {cache_path}[/green]"
    )


@app.command("infer-h0-hierarchy")
def infer_h0_hierarchy(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    manifest_csv: Annotated[
        Path, typer.Option("--manifest", help="Time-delay cosmology manifest CSV")
    ] = Path("configs/time_delay_cosmology_manifest.csv"),
    env_cache: Annotated[
        Path, typer.Option("--env-cache", help="Cached 120'' Legacy DR10 Tractor catalog Parquet")
    ] = Path("data/raw/legacy_dr10_env120_tractor.parquet"),
    env_output: Annotated[
        Path, typer.Option("--env-output", help="Output calibrated kappa_ext Parquet")
    ] = Path("data/processed/lens_environment_kappa_ext.parquet"),
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output lens H0 posteriors Parquet")
    ] = Path("data/processed/hierarchical_h0_lens_posteriors.parquet"),
    summary_json: Annotated[
        Path, typer.Option("--summary-json", help="Output hierarchical cosmology JSON")
    ] = Path("data/processed/hierarchical_h0_summary.json"),
    plots_dir: Annotated[
        Path, typer.Option("--plots-dir", help="Output directory for 4-panel hierarchical cosmology plot")
    ] = Path("outputs/physics_check/h0_hierarchy"),
    refresh_dr10: Annotated[
        bool, typer.Option("--refresh-dr10", help="Re-query Legacy Survey DR10 120'' fields even if cached")
    ] = False,
) -> None:
    """Measure Legacy DR10 120'' kappa_ext and run EPL + shear hierarchical (H0, mu_gamma') inference."""
    cfg = load_config(config)
    cfg.ensure_directories()
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    manifest = pd.read_csv(cfg.resolve_path(manifest_csv))

    comp_files = sorted(raw_dir.glob("gaia*_components.parquet"))
    comp_df = (
        pd.concat([pd.read_parquet(p) for p in comp_files], ignore_index=True).drop_duplicates(
            subset=["lens_source_id", "source_id"]
        )
        if comp_files
        else pd.DataFrame()
    )

    sightlines: list[dict[str, object]] = []
    for row in manifest.itertuples(index=False):
        sightlines.append(
            {
                "lens_source_id": int(row.lens_source_id),
                "name": str(row.known_label),
                "ra_deg": float(row.ra_lens_deg),
                "dec_deg": float(row.dec_lens_deg),
                "is_control": False,
            }
        )
    for cid, cname, cra, cdec in DEFAULT_CONTROL_SIGHTLINES:
        sightlines.append(
            {
                "lens_source_id": int(cid),
                "name": str(cname),
                "ra_deg": float(cra),
                "dec_deg": float(cdec),
                "is_control": True,
            }
        )

    cache_path = cfg.resolve_path(env_cache)
    tractor_by_id: dict[int, pd.DataFrame] = {}
    if cache_path.exists() and not refresh_dr10:
        cached_df = pd.read_parquet(cache_path)
        for sid, grp in cached_df.groupby("lens_source_id"):
            tractor_by_id[int(sid)] = grp.reset_index(drop=True)
        console.print(f"[cyan]Loaded cached 120'' DR10 Tractor environment catalog ({len(cached_df)} rows)[/cyan]")
    else:
        console.print(f"[cyan]Querying DESI Legacy Survey DR10 120'' boxes across {len(sightlines)} sightlines...[/cyan]")
        tractor_by_id = fetch_environment_tractor_boxes(sightlines, half_size_arcsec=122.0)
        non_empty = [df for df in tractor_by_id.values() if not df.empty]
        if non_empty:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            merged_env = pd.concat(non_empty, ignore_index=True)
            merged_env.to_parquet(cache_path, index=False)
            console.print(f"[green]Cached {len(merged_env)} DR10 120'' Tractor sources -> {cache_path}[/green]")

    env_estimates = calibrate_kappa_ext_catalog(sightlines, tractor_by_id)
    env_rows = [
        {
            "lens_source_id": e.lens_source_id,
            "name": e.name,
            "is_control": e.is_control,
            "ra_deg": e.ra_deg,
            "dec_deg": e.dec_deg,
            "has_dr10_coverage": e.has_dr10_coverage,
            "n_gal_120": e.n_gal_120,
            "n_gal_45": e.n_gal_45,
            "w_inv_theta": e.w_inv_theta,
            "w_lum_inv_theta": e.w_lum_inv_theta,
            "kappa_raw_sis": e.kappa_raw_sis,
            "zeta_n120": e.zeta_n120,
            "zeta_inv_theta": e.zeta_inv_theta,
            "kappa_ext_mean": e.kappa_ext_mean,
            "kappa_ext_sigma": e.kappa_ext_sigma,
            "brightest_neighbor_sep_arcsec": e.brightest_neighbor_sep_arcsec,
            "brightest_neighbor_mag_z": e.brightest_neighbor_mag_z,
            "environment_class": e.environment_class,
        }
        for e in env_estimates
    ]
    env_df = pd.DataFrame(env_rows)
    env_out_path = cfg.resolve_path(env_output)
    env_out_path.parent.mkdir(parents=True, exist_ok=True)
    env_df.to_parquet(env_out_path, index=False)
    env_map = {e.lens_source_id: e for e in env_estimates}

    lens_inputs: list[LensCosmologyInput] = []
    slope_tracks: dict[str, dict[str, np.ndarray | float]] = {}
    g_track_grid = np.linspace(1.70, 2.30, 25)

    for row in manifest.itertuples(index=False):
        lid = int(row.lens_source_id)
        sub_c = _filter_transit_split_components(comp_df[comp_df["lens_source_id"] == lid].copy())
        if "n_obs" in sub_c.columns:
            sub_c = sub_c[sub_c["n_obs"].fillna(0) >= 6].copy()
        ordered = (
            sub_c.sort_values(by=["g_mag", "g_flux"], ascending=[True, False], na_position="last")
            .head(4)
            .reset_index(drop=True)
        )
        if len(ordered) < 2:
            continue
        labels = tuple(chr(ord("A") + i) for i in range(len(ordered)))
        ra0, dec0 = float(ordered["ra"].mean()), float(ordered["dec"].mean())
        x_obs, y_obs = tangent_plane_offsets(
            ordered["ra"].to_numpy(dtype=float),
            ordered["dec"].to_numpy(dtype=float),
            ra0,
            dec0,
        )
        lx, ly = tangent_plane_offsets(
            np.array([float(row.ra_lens_deg)]),
            np.array([float(row.dec_lens_deg)]),
            ra0,
            dec0,
        )
        lens_prior = (float(lx[0]), float(ly[0]))

        delays_obs: dict[str, float] = {}
        errs_obs: dict[str, float] = {}
        for pk, col_v, col_e in (
            ("AB", "dt_ab_days", "dt_ab_err"),
            ("AC", "dt_ac_days", "dt_ac_err"),
            ("AD", "dt_ad_days", "dt_ad_err"),
        ):
            val = getattr(row, col_v, np.nan)
            err = getattr(row, col_e, np.nan)
            if pd.notna(val) and pd.notna(err) and pk[-1] in labels:
                delays_obs[pk] = float(val)
                errs_obs[pk] = float(err)

        env_e = env_map[lid]
        in_hier = str(getattr(row, "in_h0_hierarchy", "True")).strip().lower() in ("true", "1", "yes")
        excl_str = "" if pd.isna(getattr(row, "exclusion_reason", np.nan)) else str(row.exclusion_reason)
        raw_ql = getattr(row, "lens_q_light", np.nan)
        raw_pa = getattr(row, "lens_pa_deg_eon", np.nan)
        raw_qf = getattr(row, "quadrupole_sys_frac", np.nan)
        q_light_val = float(raw_ql) if pd.notna(raw_ql) else None
        pa_light_val = float(raw_pa) if pd.notna(raw_pa) else None
        quad_sys_val = float(raw_qf) if pd.notna(raw_qf) else None

        cov_json_path = cfg.resolve_path(Path("data/processed/quad_delay_covariances.json"))
        quad_cov_map: dict[str, dict[str, object]] = {}
        if cov_json_path.exists():
            import json as _json
            quad_cov_map = _json.loads(cov_json_path.read_text(encoding="utf-8"))

        cov_entry = quad_cov_map.get(str(lid))
        delay_cov_mat: np.ndarray | None = None
        if cov_entry and cov_entry.get("cov_days2") is not None:
            cov_keys = list(cov_entry.get("pair_keys", []))
            sorted_keys = sorted(delays_obs.keys())
            if cov_keys == sorted_keys:
                delay_cov_mat = np.asarray(cov_entry["cov_days2"], dtype=np.float64)

        lens_inp = LensCosmologyInput(
            lens_source_id=lid,
            name=str(row.name),
            known_label=str(row.known_label),
            image_labels=labels,
            image_x_arcsec=x_obs,
            image_y_arcsec=y_obs,
            image_fluxes=(ordered["g_flux"].to_numpy(dtype=float) if len(labels) >= 3 else None),
            lens_pos_prior_arcsec=lens_prior,
            lens_pos_sigma_arcsec=float(row.lens_pos_sigma_arcsec),
            z_lens=float(row.z_lens),
            z_lens_sigma=float(row.z_lens_sigma),
            z_source=float(row.z_source),
            z_source_sigma=float(row.z_source_sigma),
            measured_delays_vs_a_days=delays_obs,
            measured_delay_errs_days=errs_obs,
            kappa_ext_mean=env_e.kappa_ext_mean,
            kappa_ext_sigma=env_e.kappa_ext_sigma,
            in_h0_hierarchy=in_hier,
            exclusion_reason=excl_str,
            lens_q_light=q_light_val,
            lens_pa_deg_eon=pa_light_val,
            quadrupole_sys_frac=quad_sys_val,
            delay_cov_days2=delay_cov_mat,
        )
        lens_inputs.append(lens_inp)

        if lid in (4830236636170244480, 3541826024524572544, 3711531005707407104):
            pk_ref = "AD" if "AD" in delays_obs else "AB"
            curves_tr = build_epl_fermat_slope_curve(
                x_obs,
                y_obs,
                g_track_grid,
                image_labels=labels,
                image_fluxes=(ordered["g_flux"].to_numpy(dtype=float) if len(labels) >= 3 else None),
                lens_pos_prior_arcsec=lens_prior,
                lens_pos_sigma_arcsec=float(row.lens_pos_sigma_arcsec),
                lens_q_prior=q_light_val,
                lens_pa_prior_deg=pa_light_val,
            )
            h0_no_k = np.array(
                [
                    infer_h0_from_delay(
                        delays_obs[pk_ref],
                        errs_obs[pk_ref],
                        float(dphi_k),
                        float(row.z_lens),
                        float(row.z_source),
                        kappa_ext=0.0,
                    )[0]
                    for dphi_k in curves_tr[pk_ref]
                ]
            )
            slope_tracks[str(row.known_label)] = {
                "gamma_grid": g_track_grid,
                "h0_nokappa": h0_no_k,
                "h0_kappadr10": (1.0 - env_e.kappa_ext_mean) * h0_no_k,
                "kappa_ext": env_e.kappa_ext_mean,
            }

    hier = run_hierarchical_h0_inference(lens_inputs)

    p_dir = cfg.resolve_path(plots_dir)
    p_dir.mkdir(parents=True, exist_ok=True)
    plot_path = render_h0_hierarchy_summary_panel(
        env_df=env_df,
        hier_res=hier,
        slope_tracks=slope_tracks,
        out_path=p_dir / "joint_h0_hierarchy_4panel.png",
    )

    lens_rows = []
    for sp in hier.lens_posteriors:
        env_e = env_map[sp.lens_source_id]
        lens_rows.append(
            {
                "lens_source_id": sp.lens_source_id,
                "name": sp.name,
                "known_label": sp.known_label,
                "n_images": sp.n_images,
                "n_delays": sp.n_delays,
                "in_h0_hierarchy": sp.in_h0_hierarchy,
                "exclusion_reason": sp.exclusion_reason,
                "theta_e_iso_arcsec": sp.theta_e_iso_arcsec,
                "astrom_rms_iso_mas": sp.astrom_rms_iso_mas,
                "n_gal_120": env_e.n_gal_120,
                "n_gal_45": env_e.n_gal_45,
                "zeta_n120": env_e.zeta_n120,
                "kappa_ext_mean": sp.kappa_ext_mean,
                "kappa_ext_sigma": sp.kappa_ext_sigma,
                "environment_class": env_e.environment_class,
                "gamma_map": sp.gamma_map,
                "gamma_std": sp.gamma_std,
                "h0_median": sp.h0_median,
                "h0_p16": sp.h0_p16,
                "h0_p84": sp.h0_p84,
                "h0_sie_nokappa_median": sp.h0_sie_nokappa_median,
                "h0_sie_nokappa_p16": sp.h0_sie_nokappa_p16,
                "h0_sie_nokappa_p84": sp.h0_sie_nokappa_p84,
            }
        )
    out_df = pd.DataFrame(lens_rows)
    out_path = cfg.resolve_path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    summary_payload = {
        "n_lenses_total": len(lens_rows),
        "n_lenses_in_hierarchy": int(sum(1 for r in lens_rows if r["in_h0_hierarchy"])),
        "n_control_sightlines": int(env_df["is_control"].sum()),
        "h0_epl_kappadr10_slacs_prior": {
            "median": hier.h0_slacs_median,
            "p16": hier.h0_slacs_p16,
            "p84": hier.h0_slacs_p84,
            "err_minus": hier.h0_slacs_median - hier.h0_slacs_p16,
            "err_plus": hier.h0_slacs_p84 - hier.h0_slacs_median,
        },
        "h0_epl_kappadr10_flat_prior": {
            "median": hier.h0_flat_median,
            "p16": hier.h0_flat_p16,
            "p84": hier.h0_flat_p84,
            "err_minus": hier.h0_flat_median - hier.h0_flat_p16,
            "err_plus": hier.h0_flat_p84 - hier.h0_flat_median,
        },
        "h0_naive_sie_nokappa": {
            "median": hier.h0_sie_nokappa_median,
            "p16": hier.h0_sie_nokappa_p16,
            "p84": hier.h0_sie_nokappa_p84,
        },
        "mu_gamma_slacs_prior": {
            "median": hier.mu_gamma_slacs_median,
            "std": hier.mu_gamma_slacs_std,
        },
        "mu_gamma_flat_prior": {
            "median": hier.mu_gamma_flat_median,
            "std": hier.mu_gamma_flat_std,
        },
        "figure_path": str(plot_path),
    }
    sum_path = cfg.resolve_path(summary_json)
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    tbl = Table(title="Legacy DR10 120'' Group κ_ext + EPL Mass-Slope Hierarchical H0 Results")
    for col in (
        "known_label",
        "in_H0",
        "N120/N45",
        "kappa_ext",
        "env_class",
        "gamma'",
        "H0 (EPL+κ_ext)",
        "H0 (SIE, κ=0)",
    ):
        tbl.add_column(col)
    for r in lens_rows:
        h_epl_str = (
            f"{r['h0_median']:.1f} +{r['h0_p84'] - r['h0_median']:.1f}/-{r['h0_median'] - r['h0_p16']:.1f}"
            if r["in_h0_hierarchy"]
            else "—"
        )
        h_sie_str = (
            f"{r['h0_sie_nokappa_median']:.1f}"
            if r["in_h0_hierarchy"]
            else "—"
        )
        tbl.add_row(
            str(r["known_label"]),
            "YES" if r["in_h0_hierarchy"] else "audit",
            f"{r['n_gal_120']}/{r['n_gal_45']}",
            f"{r['kappa_ext_mean']:+.03f}±{r['kappa_ext_sigma']:.03f}",
            str(r["environment_class"]),
            f"{r['gamma_map']:.2f}±{r['gamma_std']:.2f}",
            h_epl_str,
            h_sie_str,
        )
    console.print(tbl)
    console.print(
        f"[bold green]Joint Hierarchical H0 (EPL + DR10 κ_ext, SLACS μ_γ' prior): "
        f"{hier.h0_slacs_median:.1f} +{hier.h0_slacs_p84 - hier.h0_slacs_median:.1f}"
        f"/-{hier.h0_slacs_median - hier.h0_slacs_p16:.1f} km/s/Mpc "
        f"(Flat μ_γ': {hier.h0_flat_median:.1f} +{hier.h0_flat_p84 - hier.h0_flat_median:.1f}"
        f"/-{hier.h0_flat_median - hier.h0_flat_p16:.1f})[/bold green]"
    )
    console.print(f"[green]Saved posteriors -> {out_path} & figure -> {plot_path}[/green]")


@app.command("watch-rubin")
def watch_rubin(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
    watchlist: Annotated[
        Path, typer.Option("--watchlist", help="Master Rubin watchlist CSV")
    ] = Path("configs/rubin_master_watchlist.csv"),
    state_json: Annotated[
        Path, typer.Option("--state-json", help="Persisted Rubin watch state JSON")
    ] = Path("data/processed/rubin_watch_state.json"),
    sources_out: Annotated[
        Path, typer.Option("--sources-out", help="Output polled Fink diaSources Parquet")
    ] = Path("data/raw/rubin_watch_sources.parquet"),
    fp_out: Annotated[
        Path, typer.Option("--fp-out", help="Output polled Fink forced-photometry Parquet")
    ] = Path("data/raw/rubin_watch_fp.parquet"),
    digest_out: Annotated[
        Path, typer.Option("--digest-out", help="Output Markdown monitoring digest")
    ] = Path("outputs/rubin_watch/latest_digest.md"),
    refit_updated: Annotated[
        bool, typer.Option("--refit-updated/--no-refit-updated", help="Re-fit 12-yr GP only on targets with new epochs")
    ] = True,
    live_gemini: Annotated[
        bool, typer.Option("--live-gemini", help="Generate low-tier model_router brief via Gemini API")
    ] = False,
    offline_dry_run: Annotated[
        bool, typer.Option("--offline-dry-run", help="Skip live Fink poll and evaluate cached parquets")
    ] = False,
) -> None:
    """Poll Fink LSST across the master watchlist, re-fit updated lenses, and write a Markdown digest."""
    from datetime import UTC, datetime

    cfg = load_config(config)
    cfg.ensure_directories()
    wl_path = cfg.resolve_path(watchlist)
    wl_df = pd.read_csv(wl_path)
    state_path = cfg.resolve_path(state_json)
    raw_dir = cfg.resolve_path(cfg.paths.raw_dir)
    src_path = cfg.resolve_path(sources_out)
    fp_path = cfg.resolve_path(fp_out)
    dig_path = cfg.resolve_path(digest_out)

    prev_state = load_watch_state(state_path)
    if not prev_state:
        prev_state = seed_state_from_cached_parquets(raw_dir)

    if offline_dry_run:
        src_df = pd.read_parquet(src_path) if src_path.exists() else pd.DataFrame()
        fp_df = pd.read_parquet(fp_path) if fp_path.exists() else pd.DataFrame()
    else:
        query_df = wl_df.rename(columns={"ra_deg": "ra_center", "dec_deg": "dec_center"})[
            ["lens_source_id", "ra_center", "dec_center"]
        ]
        with FinkLSSTClient(cfg.rubin) as client:
            src_df, fp_df = client.match_multiplets(query_df, max_targets=len(query_df))
        src_path.parent.mkdir(parents=True, exist_ok=True)
        src_df.to_parquet(src_path, index=False)
        fp_df.to_parquet(fp_path, index=False)

    prelim = compute_watch_statuses(wl_df, src_df, fp_df, prev_state)
    updated_ids = [s.lens_source_id for s in prelim if s.has_new_data]

    refit_by_id: dict[int, dict[str, object]] = {}
    if refit_updated and updated_ids:
        obs_files = sorted(raw_dir.glob("gaia*_observations.parquet"))
        comp_files = sorted(raw_dir.glob("gaia*_components.parquet"))
        gaia_obs = (
            pd.concat([pd.read_parquet(p) for p in obs_files], ignore_index=True).drop_duplicates(
                subset=["lens_source_id", "source_id", "epoch"]
            )
            if obs_files
            else pd.DataFrame()
        )
        gaia_comp = (
            pd.concat([pd.read_parquet(p) for p in comp_files], ignore_index=True).drop_duplicates(
                subset=["lens_source_id", "source_id"]
            )
            if comp_files
            else pd.DataFrame()
        )
        for lid in updated_ids:
            sub_c = _filter_transit_split_components(gaia_comp[gaia_comp["lens_source_id"] == lid].copy())
            sub_o = gaia_obs[gaia_obs["lens_source_id"] == lid].copy()
            if len(sub_c) < 2 or sub_o.empty:
                continue
            sub_s = src_df[src_df["lens_source_id"] == lid].copy() if not src_df.empty else pd.DataFrame()
            sub_f = fp_df[fp_df["lens_source_id"] == lid].copy() if not fp_df.empty else pd.DataFrame()
            try:
                lc_joint, _ = build_joint_gaia_rubin_lightcurve(
                    sub_o,
                    sub_c,
                    sub_s,
                    sub_f,
                    match_radius_arcsec=cfg.astrometry.component_match_radius_arcsec,
                )
                if len(lc_joint) < 12 or lc_joint["component"].nunique() < 2:
                    continue
                res_m1 = fit_resolved_multiband_drw(lc_joint, delay_min_days=-200.0, delay_max_days=200.0, delay_grid_steps=161)
                res_m2 = fit_microlensed_multiband_drw(lc_joint, delay_min_days=-200.0, delay_max_days=200.0, delay_grid_steps=161)
                use_m2 = res_m2.delta_bic > res_m1.delta_bic + 2.0
                best_r = res_m2 if use_m2 else res_m1
                refit_by_id[lid] = {
                    "best_model": "M2_MICROLENSED" if use_m2 else "M1_STATIC_DRW",
                    "best_delta_bic": float(best_r.delta_bic),
                    "best_delay_ab_days": float(best_r.delay_days),
                }
            except Exception as exc:
                console.print(f"[yellow]Selective GP refit skipped for {lid}: {exc}[/yellow]")

    statuses = compute_watch_statuses(wl_df, src_df, fp_df, prev_state, refit_by_id=refit_by_id)
    polled_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    router = ModelRouter(cfg.model_router)
    brief_md, route = synthesize_routine_brief(statuses, router=router, live_gemini=live_gemini)
    digest_md = render_watch_digest_markdown(statuses, brief_md=brief_md, route=route, polled_utc=polled_utc)

    dig_path.parent.mkdir(parents=True, exist_ok=True)
    dig_path.write_text(digest_md, encoding="utf-8")
    save_watch_state(state_path, statuses, polled_utc=polled_utc)

    n_active = sum(1 for s in statuses if s.n_dia_sources > 0 or s.n_fp_rows > 0)
    n_updated = sum(1 for s in statuses if s.has_new_data)
    console.print(
        f"[green]Rubin watch complete ({polled_utc}): {len(statuses)} watched, {n_active} Rubin-active, "
        f"{n_updated} updated ({len(refit_by_id)} GP refits) -> {dig_path}[/green]"
    )


@app.command("show-model-routes")
def show_model_routes(
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
) -> None:
    """Display the resolved stage-to-tier Gemini model_router table."""
    cfg = load_config(config, load_env=False)
    router = ModelRouter(cfg.model_router)
    tbl = Table(title=f"Gemini model_router (max_tier={cfg.model_router.max_tier}, allow_fallback_upgrade={cfg.model_router.allow_fallback_upgrade})")
    tbl.add_column("Stage", style="cyan")
    tbl.add_column("Tier", style="magenta")
    tbl.add_column("Model", style="green")
    tbl.add_column("Thinking", style="yellow")
    tbl.add_column("Fallback Chain")
    for row in router.describe_routes():
        tbl.add_row(row["stage"], row["tier"], row["model"], row["thinking_level"], row["fallbacks"])
    console.print(tbl)


@app.command("fit-hst-astrometry")
def fit_hst_astrometry(
    manifest: Annotated[Path, typer.Option("--manifest", help="Cosmology manifest CSV")] = Path("configs/time_delay_cosmology_manifest.csv"),
    cutout_root: Annotated[Path, typer.Option("--cutout-root", help="Cached HST FITS cutouts directory")] = Path("data/raw/hst_cutouts"),
    output_csv: Annotated[Path, typer.Option("--output-csv", help="Output HST deflector astrometry CSV")] = Path("outputs/hst_astrometry/hst_deflector_fits.csv"),
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
) -> None:
    """Fit Gaia-anchored HST PSF-subtracted deflectors with calibrated SNRs and AB magnitudes."""
    from gravlens_rubin.hst_astrometry import run_hst_deflector_batch

    cfg = load_config(config, load_env=False)
    mf = pd.read_csv(cfg.resolve_path(manifest))
    targets = [(int(r.lens_source_id), str(r.known_label)) for r in mf.itertuples(index=False)]
    df = run_hst_deflector_batch(
        targets,
        cutout_root=cfg.resolve_path(cutout_root),
        raw_dir=cfg.resolve_path(Path("data/raw")),
        out_csv=cfg.resolve_path(output_csv),
    )
    tbl = Table(title=f"HST Gaia-Anchored Deflector Fits ({len(df)} targets)")
    for col in ("label", "instrument", "filter", "r_A_arcsec", "r_B_arcsec", "q_light", "pa_deg_eon", "ab_mag", "calibrated_snr"):
        tbl.add_column(col)
    for r in df.itertuples(index=False):
        tbl.add_row(
            str(r.label),
            str(r.instrument),
            str(r.filter),
            f"{r.r_A_arcsec:.3f}",
            f"{r.r_B_arcsec:.3f}",
            f"{r.q_light:.3f}",
            f"{r.pa_deg_eon:.1f}",
            f"{r.ab_mag:.2f}" if pd.notna(r.ab_mag) else "—",
            f"{r.calibrated_snr:+.1f}",
        )
    console.print(tbl)
    console.print(f"[green]Saved calibrated HST deflector fits -> {output_csv}[/green]")


@app.command("fit-einstein-rings")
def fit_einstein_rings(
    cutout_root: Annotated[Path, typer.Option("--cutout-root", help="Cached HST FITS cutouts directory")] = Path("data/raw/hst_cutouts"),
    output_csv: Annotated[Path, typer.Option("--output-csv", help="Output HST Einstein-ring fits CSV")] = Path("outputs/hst_astrometry/hst_einstein_ring_fits.csv"),
    plots_dir: Annotated[Path, typer.Option("--plots-dir", help="Diagnostic ring plots directory")] = Path("outputs/hst_astrometry/einstein_rings"),
    config: Annotated[Path | None, typer.Option("--config", help="Path to pipeline.yaml")] = None,
) -> None:
    """Fit pixel-level HST Einstein-ring EPL+Shear models to resolved 2-image HST doubles."""
    from gravlens_rubin.einstein_ring import fit_hst_einstein_ring
    from gravlens_rubin.hst_astrometry import load_gaia_components_sorted, pick_best_hst_fits

    cfg = load_config(config, load_env=False)
    targets = [
        (2959785663027256832, "J0504-2446"),
        (4830236636170244480, "DES J0407-5006"),
        (6835936404342726400, "PS J2122-1621"),
    ]
    rows: list[dict[str, object]] = []
    for lid, label in targets:
        fpath = pick_best_hst_fits(cfg.resolve_path(cutout_root) / str(lid))
        if fpath is None:
            continue
        comps = load_gaia_components_sorted(cfg.resolve_path(Path("data/raw")), lid)
        if len(comps) < 2:
            continue
        out_png = cfg.resolve_path(plots_dir) / f"{lid}_einstein_ring.png"
        res = fit_hst_einstein_ring(fpath, comps, lens_source_id=lid, label=label, plot_path=out_png)
        rows.append(
            {
                "lens_source_id": res.lens_source_id,
                "label": res.label,
                "instrument": res.instrument,
                "filter": res.filter_name,
                "theta_e_arcsec": round(res.theta_e_arcsec, 4),
                "q_mass": round(res.q_mass, 3),
                "pa_mass_deg_eon": round(res.pa_mass_deg_eon, 1),
                "gamma_ext": round(res.gamma_ext, 4),
                "gamma_ext_pa_deg_eon": round(res.gamma_ext_pa_deg_eon, 1),
                "ring_snr": round(res.ring_snr, 1),
                "ring_reduced_chi2": round(res.ring_reduced_chi2, 2),
                "delta_fermat_ab_arcsec2": round(res.delta_fermat_ab_arcsec2, 4),
                "quadrupole_sys_frac_est": round(res.quadrupole_sys_frac_est, 2),
                "astrom_rms_mas": round(res.astrom_rms_mas, 2),
            }
        )
    df = pd.DataFrame(rows)
    out_p = cfg.resolve_path(output_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)
    console.print(f"[green]Saved {len(df)} HST Einstein-ring EPL+Shear fits -> {output_csv}[/green]")


@app.command("export-bq-sql")
def export_bq_sql(
    gravlens_bq_table: Annotated[str, typer.Argument(help="BigQuery table path for uploaded GravLens multiplets")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output SQL path")] = Path("outputs/pitt_google_xmatch.sql"),
) -> None:
    """Generate a customized Pitt-Google BigQuery cross-match SQL script."""
    sql = build_pitt_google_xmatch_sql(gravlens_bq_table)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(sql, encoding="utf-8")
    console.print(f"[green]Wrote Pitt-Google BigQuery SQL -> {output}[/green]")


if __name__ == "__main__":
    app()
