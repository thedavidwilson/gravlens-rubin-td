"""Diagnostic visualization helpers for Gaia DR4 2014-2020 epoch time-delay inference."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from gravlens_rubin.astrometry import associate_alerts_to_components, tangent_plane_offsets
from gravlens_rubin.drw_model import (
    MultiImageQuadFitResult,
    TimeDelayFitResult,
    clean_and_bin_lightcurve,
    predict_microlensing_component,
)
from gravlens_rubin.io_gaia import (
    GAIA_EPOCH_ZERO_MJD,
    _filter_transit_split_components,
    prepare_gaia_epoch_lightcurve,
)
from gravlens_rubin.lens_mass import SIELensFitResult, evaluate_jacobian_and_parity

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def compute_shifted_overlap_and_corr(
    binned_lc: pd.DataFrame,
    delay_ab_days: float,
    *,
    max_interp_gap_days: float = 90.0,
) -> tuple[float, float]:
    """Compute overlapping baseline (days) and linear-interpolated Pearson r after shifting B by `-delay_ab_days`."""
    df_a = binned_lc[binned_lc["component"] == "A"].sort_values("mjd")
    df_b = binned_lc[binned_lc["component"] == "B"].sort_values("mjd")
    if len(df_a) < 4 or len(df_b) < 4:
        return 0.0, float("nan")

    ta = df_a["mjd"].to_numpy(dtype=float)
    fa = df_a["flux"].to_numpy(dtype=float)
    tb_shifted = df_b["mjd"].to_numpy(dtype=float) - float(delay_ab_days)
    fb = df_b["flux"].to_numpy(dtype=float)

    t_start = max(float(ta.min()), float(tb_shifted.min()))
    t_end = min(float(ta.max()), float(tb_shifted.max()))
    overlap_days = max(0.0, t_end - t_start)
    if overlap_days < 20.0:
        return overlap_days, float("nan")

    in_range = (tb_shifted >= ta.min()) & (tb_shifted <= ta.max())
    tb_in = tb_shifted[in_range]
    fb_in = fb[in_range]
    if len(tb_in) < 4:
        return overlap_days, float("nan")

    # Restrict correlation to epochs reasonably close to an actual A measurement
    nearest_gap = np.min(np.abs(tb_in[:, None] - ta[None, :]), axis=1)
    valid = nearest_gap <= max_interp_gap_days
    if int(np.sum(valid)) < 4:
        return overlap_days, float("nan")

    fa_interp = np.interp(tb_in[valid], ta, fa)
    fb_use = fb_in[valid]
    if np.std(fa_interp) <= 0 or np.std(fb_use) <= 0:
        return overlap_days, float("nan")
    corr = float(np.corrcoef(fa_interp, fb_use)[0, 1])
    return overlap_days, corr


def render_gaia_epoch_delay_panel(
    *,
    binned_lc: pd.DataFrame,
    fit_res: TimeDelayFitResult,
    lens_source_id: int,
    name: str,
    cohort_role: str,
    ab_to_id12_sign: int,
    minvar: float,
    dlogvar: float,
    known_delay_days: float | None = None,
    known_delay_err_days: float | None = None,
    known_delay_convention: str = "",
    out_path: Path,
) -> Path:
    """Render 2-panel Gaia DR4 2014-2020 shifted G-band light curve + delta log-L profile."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2), dpi=150)

    df_a = binned_lc[binned_lc["component"] == "A"].sort_values("mjd")
    df_b = binned_lc[binned_lc["component"] == "B"].sort_values("mjd")

    ta = df_a["mjd"].to_numpy(float)
    fa = df_a["flux"].to_numpy(float)
    ea = df_a["flux_err"].to_numpy(float)

    tb_shift = df_b["mjd"].to_numpy(float) - fit_res.delay_days
    scale_ba = max(fit_res.flux_ratio, 1e-3)
    # Match median level in overlap (accounting for constant/linear microlensing offset)
    med_a = float(np.median(fa)) if len(fa) else 1.0
    med_b = float(np.median(df_b["flux"].to_numpy(float))) if len(df_b) else 1.0
    fb_scaled = (df_b["flux"].to_numpy(float) - med_b) / scale_ba + med_a
    eb_scaled = df_b["flux_err"].to_numpy(float) / scale_ba

    ax1.errorbar(
        ta,
        fa,
        yerr=ea,
        fmt="o",
        ms=4.2,
        color="#1d3557",
        ecolor="#457b9d",
        elinewidth=0.9,
        alpha=0.88,
        label=f"Comp A (N={len(df_a)})",
    )
    ax1.errorbar(
        tb_shift,
        fb_scaled,
        yerr=eb_scaled,
        fmt="s",
        ms=4.0,
        color="#e63946",
        ecolor="#f4a261",
        elinewidth=0.9,
        alpha=0.82,
        label=f"Comp B shifted by {-fit_res.delay_days:+.1f} d (×1/{scale_ba:.2f}, N={len(df_b)})",
    )
    ax1.set_xlabel("Gaia Epoch MJD (B subtracted by Δt_AB)", fontsize=9.0)
    ax1.set_ylabel("Calibrated G Flux (e⁻ / s, B scaled to A)", fontsize=9.0)
    ax1.set_title(
        f"Shifted Gaia DR4 Light Curves | minvar={minvar:.3f}, dlogvar={dlogvar:.3f}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="best", fontsize=7.8)

    # Panel 2: Profile log-likelihood relative to uncoupled DRW null (H0)
    d_grid = fit_res.delay_grid
    dll_grid = fit_res.profile_log_likelihood - fit_res.log_likelihood_null
    ax2.plot(d_grid, dll_grid, color="#1d3557", lw=1.6, label="Profile Δln L(Δt_AB) vs H0")
    ax2.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax2.axvline(
        fit_res.delay_days,
        color="#e63946",
        ls="--",
        lw=1.5,
        label=f"Best Δt_AB = {fit_res.delay_days:+.1f} ± {fit_res.delay_err_days:.1f} d (ΔBIC={fit_res.delta_bic:+.1f})",
    )

    if known_delay_days is not None and np.isfinite(known_delay_days):
        if known_delay_convention == "id12":
            lit_ab = float(known_delay_days) * float(ab_to_id12_sign)
            err_ab = float(known_delay_err_days) if (known_delay_err_days and np.isfinite(known_delay_err_days)) else 0.0
            ax2.axvline(lit_ab, color="#2a9d8f", ls="-", lw=1.6, label=f"Published Gaia Δt = {lit_ab:+.1f}±{err_ab:.0f} d")
            if err_ab > 0:
                ax2.axvspan(lit_ab - err_ab, lit_ab + err_ab, color="#2a9d8f", alpha=0.15)
        else:
            mag_lit = abs(float(known_delay_days))
            err_ab = float(known_delay_err_days) if (known_delay_err_days and np.isfinite(known_delay_err_days)) else 0.0
            for sgn, lbl in ((1.0, f"Lit |Δt| = {mag_lit:.1f} d"), (-1.0, None)):
                ax2.axvline(sgn * mag_lit, color="#2a9d8f", ls="-.", lw=1.4, label=lbl)
                if err_ab > 0:
                    ax2.axvspan(sgn * mag_lit - err_ab, sgn * mag_lit + err_ab, color="#2a9d8f", alpha=0.14)

    ax2.set_xlabel("Trial Time Delay Δt_AB (days, + means A leads B)", fontsize=9.0)
    ax2.set_ylabel("Δln L = ln L(coupled Δt) − ln L(uncoupled H0)", fontsize=9.0)
    ax2.set_title(
        f"DRW Delay Scan | τ={fit_res.tau_days:.0f} d, r_BA={fit_res.flux_ratio:.2f}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="best", fontsize=7.6)

    fig.suptitle(f"{name} ({lens_source_id}) — {cohort_role}", fontsize=10.3, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_joint_gaia_rubin_lightcurve(
    *,
    lens_source_id: int,
    gaia_obs_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    rubin_sources_df: pd.DataFrame,
    rubin_fp_df: pd.DataFrame,
    match_radius_arcsec: float = 0.85,
    gaia_bin_days: float = 2.0,
    gaia_mad_sigma: float = 4.5,
    rubin_bin_days: float = 0.5,
    rubin_mad_sigma: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Construct a unified 12-year (2014-2026) resolved A & B light curve spanning Gaia DR4 G + Rubin ugrizy."""
    raw_gaia, gaia_meta = prepare_gaia_epoch_lightcurve(gaia_obs_df, comp_df, lens_source_id)
    gaia_binned = (
        clean_and_bin_lightcurve(raw_gaia, mad_sigma=gaia_mad_sigma, bin_width_days=gaia_bin_days)
        if not raw_gaia.empty
        else pd.DataFrame(columns=["mjd", "flux", "flux_err", "band", "component"])
    )
    if not gaia_binned.empty:
        gaia_binned = gaia_binned.copy()
        gaia_binned["band"] = "Gaia_G"

    sub_comp = _filter_transit_split_components(
        comp_df[comp_df["lens_source_id"] == int(lens_source_id)].copy()
    )
    sub_src_raw = (
        rubin_sources_df[rubin_sources_df["lens_source_id"] == int(lens_source_id)].copy()
        if not rubin_sources_df.empty and "lens_source_id" in rubin_sources_df.columns
        else pd.DataFrame()
    )
    if "isDipole" in sub_src_raw.columns:
        sub_src = sub_src_raw[~sub_src_raw["isDipole"].fillna(False)].copy()
    else:
        sub_src = sub_src_raw.copy()
    # If all alerts had catalog-level isDipole (e.g. wide opposite-sign pair), keep raw positions for diaObject mapping
    mapping_src = sub_src if not sub_src.empty else sub_src_raw

    sub_fp = (
        rubin_fp_df[rubin_fp_df["lens_source_id"] == int(lens_source_id)].copy()
        if not rubin_fp_df.empty and "lens_source_id" in rubin_fp_df.columns
        else pd.DataFrame()
    )

    rubin_frames: list[pd.DataFrame] = []
    if len(sub_comp) >= 2 and not mapping_src.empty:
        assoc_src = associate_alerts_to_components(
            mapping_src, sub_comp, match_radius_arcsec=match_radius_arcsec
        )
        if not sub_fp.empty and "diaObjectId" in assoc_src.columns and "diaObjectId" in sub_fp.columns:
            obj_coords = assoc_src.groupby("diaObjectId", as_index=False).agg(
                ra=("ra", "median"), dec=("dec", "median")
            )
            obj_assoc = associate_alerts_to_components(
                obj_coords, sub_comp, match_radius_arcsec=match_radius_arcsec
            )
            obj_to_comp = dict(
                zip(
                    obj_assoc["diaObjectId"].astype(str),
                    obj_assoc["matched_component_label"],
                    strict=True,
                )
            )
            f_col = "psfFlux" if "psfFlux" in sub_fp.columns else "scienceFlux"
            e_col = "psfFluxErr" if f_col == "psfFlux" else "scienceFluxErr"
            if {f_col, e_col, "midpointMjdTai", "band"} <= set(sub_fp.columns):
                fp_map = sub_fp.copy()
                fp_map["component"] = fp_map["diaObjectId"].astype(str).map(obj_to_comp)
                fp_ab = (
                    fp_map[fp_map["component"].isin(["A", "B"])]
                    .rename(columns={"midpointMjdTai": "mjd", f_col: "flux", e_col: "flux_err"})
                    .dropna(subset=["mjd", "flux", "flux_err", "band"])
                )
                if not fp_ab.empty:
                    fp_ab = fp_ab.copy()
                    fp_ab["band"] = "LSST_" + fp_ab["band"].astype(str).str.strip()
                    rubin_frames.append(
                        clean_and_bin_lightcurve(
                            fp_ab[["mjd", "flux", "flux_err", "band", "component"]],
                            mad_sigma=rubin_mad_sigma,
                            bin_width_days=rubin_bin_days,
                        )
                    )

        # Supplement any component missing from forced_phot using dipole-free diaSources
        covered_comps = (
            set(pd.concat(rubin_frames, ignore_index=True)["component"].unique())
            if rubin_frames
            else set()
        )
        if not sub_src.empty and len({"A", "B"} - covered_comps) > 0:
            assoc_clean = associate_alerts_to_components(
                sub_src, sub_comp, match_radius_arcsec=match_radius_arcsec
            )
            f_col = "psfFlux" if "psfFlux" in assoc_clean.columns else "scienceFlux"
            e_col = "psfFluxErr" if f_col == "psfFlux" else "scienceFluxErr"
            if {f_col, e_col, "midpointMjdTai", "band"} <= set(assoc_clean.columns):
                src_ab = (
                    assoc_clean[assoc_clean["matched_component_label"].isin({"A", "B"} - covered_comps)]
                    .rename(
                        columns={
                            "midpointMjdTai": "mjd",
                            f_col: "flux",
                            e_col: "flux_err",
                            "matched_component_label": "component",
                        }
                    )
                    .dropna(subset=["mjd", "flux", "flux_err", "band"])
                )
                if not src_ab.empty:
                    src_ab = src_ab.copy()
                    src_ab["band"] = "LSST_" + src_ab["band"].astype(str).str.strip()
                    rubin_frames.append(
                        clean_and_bin_lightcurve(
                            src_ab[["mjd", "flux", "flux_err", "band", "component"]],
                            mad_sigma=rubin_mad_sigma,
                            bin_width_days=rubin_bin_days,
                        )
                    )

    rubin_binned = (
        pd.concat(rubin_frames, ignore_index=True)
        if rubin_frames
        else pd.DataFrame(columns=["mjd", "flux", "flux_err", "band", "component"])
    )
    # Keep only (component, band) groups with >= 2 epochs so GLS per-(component, band) mean offsets leave >=1 DOF
    if not rubin_binned.empty:
        counts = rubin_binned.groupby(["component", "band"])["mjd"].transform("count")
        rubin_binned = rubin_binned[counts >= 2].reset_index(drop=True)

    joint_lc = (
        pd.concat([gaia_binned, rubin_binned], ignore_index=True)
        .sort_values("mjd")
        .reset_index(drop=True)
    )

    n_gaia_a = int((gaia_binned["component"] == "A").sum()) if not gaia_binned.empty else 0
    n_gaia_b = int((gaia_binned["component"] == "B").sum()) if not gaia_binned.empty else 0
    n_rubin_a = int((rubin_binned["component"] == "A").sum()) if not rubin_binned.empty else 0
    n_rubin_b = int((rubin_binned["component"] == "B").sum()) if not rubin_binned.empty else 0
    rubin_bands = (
        ",".join(sorted(rubin_binned["band"].str.replace("LSST_", "", regex=False).unique().tolist()))
        if not rubin_binned.empty
        else ""
    )
    span_years = (
        float(joint_lc["mjd"].max() - joint_lc["mjd"].min()) / 365.25 if len(joint_lc) >= 2 else 0.0
    )

    meta = {
        **gaia_meta,
        "n_gaia_a": n_gaia_a,
        "n_gaia_b": n_gaia_b,
        "n_rubin_a": n_rubin_a,
        "n_rubin_b": n_rubin_b,
        "rubin_bands": rubin_bands,
        "total_baseline_years": span_years,
    }
    return joint_lc, meta


def render_joint_microlensing_panel(
    *,
    joint_lc: pd.DataFrame,
    micro_res: TimeDelayFitResult,
    static_res: TimeDelayFitResult,
    lens_source_id: int,
    name: str,
    cohort_role: str,
    ab_to_id12_sign: int,
    known_delay_days: float | None = None,
    known_delay_err_days: float | None = None,
    known_delay_convention: str = "",
    out_path: Path,
) -> Path:
    """Render 3-panel 12-year Joint Gaia+Rubin & Microlensing GP diagnostic plot."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.3), dpi=150)

    gaia_df = joint_lc[joint_lc["band"] == "Gaia_G"].copy()
    df_a = gaia_df[gaia_df["component"] == "A"].sort_values("mjd")
    df_b = gaia_df[gaia_df["component"] == "B"].sort_values("mjd")

    scale_ba = max(micro_res.flux_ratio, 1e-3)
    if not df_a.empty and not df_b.empty:
        ta = df_a["mjd"].to_numpy(float)
        fa = df_a["flux"].to_numpy(float)
        ea = df_a["flux_err"].to_numpy(float)
        tb = df_b["mjd"].to_numpy(float)
        fb = df_b["flux"].to_numpy(float)
        eb = df_b["flux_err"].to_numpy(float)

        _, m_mean, _ = predict_microlensing_component(
            joint_lc, micro_res, target_band="Gaia_G", t_eval=tb
        )
        fb_detrend = fb - m_mean
        med_a = float(np.median(fa))
        med_b_raw = float(np.median(fb))
        med_b_det = float(np.median(fb_detrend))

        tb_shift = tb - micro_res.delay_days
        fb_raw_scaled = (fb - med_b_raw) / scale_ba + med_a
        fb_det_scaled = (fb_detrend - med_b_det) / scale_ba + med_a

        ax1.scatter(
            tb_shift,
            fb_raw_scaled,
            marker="s",
            s=16,
            color="#f4a261",
            alpha=0.38,
            label="B shifted (raw before μ-lens corr)",
        )
        ax1.errorbar(
            ta,
            fa,
            yerr=ea,
            fmt="o",
            ms=4.0,
            color="#1d3557",
            ecolor="#457b9d",
            elinewidth=0.85,
            alpha=0.88,
            label=f"Gaia A (N={len(df_a)})",
        )
        ax1.errorbar(
            tb_shift,
            fb_det_scaled,
            yerr=eb / scale_ba,
            fmt="s",
            ms=3.8,
            color="#e63946",
            ecolor="#e76f51",
            elinewidth=0.85,
            alpha=0.86,
            label=f"Gaia B μ-detrended ({-micro_res.delay_days:+.1f} d)",
        )
    ax1.set_xlabel("Gaia Epoch MJD (B shifted by −Δt_AB)", fontsize=8.8)
    ax1.set_ylabel("Gaia G Flux (e⁻ / s, scaled to A)", fontsize=8.8)
    ax1.set_title(
        f"Microlensing-Detrended Gaia LC | σ_μ={micro_res.sigma_micro:.2f}, τ_μ={micro_res.tau_micro_days:.0f} d",
        fontsize=9.2,
        fontweight="bold",
    )
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="best", fontsize=7.2)

    # Panel 2: Full 12-Year Standardized Multi-Survey Timeline (2014-2026)
    for (comp_lbl, is_rubin), grp in joint_lc.groupby(
        [joint_lc["component"], joint_lc["band"].str.startswith("LSST_")]
    ):
        # Z-score within each (component, band) so Gaia e-/s and Rubin nJy appear on one clean 12-yr axis
        z_parts: list[pd.DataFrame] = []
        for _, bgrp in grp.groupby("band"):
            vals = bgrp["flux"].to_numpy(float)
            errs = bgrp["flux_err"].to_numpy(float)
            med = float(np.median(vals))
            sc = max(float(np.std(vals - med)), float(np.median(errs)), 1e-6)
            part = bgrp.copy()
            part["z_flux"] = (vals - med) / sc
            part["z_err"] = errs / sc
            z_parts.append(part)
        zdf = pd.concat(z_parts, ignore_index=True)
        t_plot = zdf["mjd"].to_numpy(float) - (micro_res.delay_days if comp_lbl == "B" else 0.0)
        color = ("#1d3557" if not is_rubin else "#00b4d8") if comp_lbl == "A" else ("#e63946" if not is_rubin else "#ff9f1c")
        marker = ("o" if not is_rubin else "^") if comp_lbl == "A" else ("s" if not is_rubin else "D")
        src_tag = "LSST ugriz" if is_rubin else "Gaia G"
        ax2.errorbar(
            t_plot,
            zdf["z_flux"].to_numpy(float),
            yerr=zdf["z_err"].to_numpy(float),
            fmt=marker,
            ms=4.2 if is_rubin else 3.4,
            color=color,
            alpha=0.85,
            elinewidth=0.75,
            label=f"{src_tag} {comp_lbl} (N={len(zdf)})",
        )
    ax2.set_xlabel("Shifted MJD (2014–2026 12-Yr Baseline)", fontsize=8.8)
    ax2.set_ylabel("Normalized Variation (ΔF / σ_band)", fontsize=8.8)
    span_yr = (float(joint_lc["mjd"].max() - joint_lc["mjd"].min()) / 365.25) if len(joint_lc) >= 2 else 0.0
    ax2.set_title(f"12-Year Gaia + Rubin Timeline ({span_yr:.1f} yr, N={len(joint_lc)})", fontsize=9.2, fontweight="bold")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="best", fontsize=7.2)

    # Panel 3: Static DRW vs Microlensed Joint GP Profile Log-Likelihood
    ax3.plot(
        static_res.delay_grid,
        static_res.profile_log_likelihood - static_res.log_likelihood_null,
        color="#6c757d",
        ls="--",
        lw=1.2,
        alpha=0.8,
        label=f"Static DRW (ΔBIC={static_res.delta_bic:+.1f})",
    )
    ax3.plot(
        micro_res.delay_grid,
        micro_res.profile_log_likelihood - micro_res.log_likelihood_null,
        color="#d90429",
        lw=1.7,
        label=f"Joint + Mat52 μ-GP: {micro_res.delay_days:+.1f}±{micro_res.delay_err_days:.1f} d (ΔBIC={micro_res.delta_bic:+.1f})",
    )
    ax3.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax3.axvline(micro_res.delay_days, color="#d90429", ls="--", lw=1.4)

    if known_delay_days is not None and np.isfinite(known_delay_days):
        if known_delay_convention == "id12":
            lit_ab = float(known_delay_days) * float(ab_to_id12_sign)
            err_ab = float(known_delay_err_days) if (known_delay_err_days and np.isfinite(known_delay_err_days)) else 0.0
            ax3.axvline(lit_ab, color="#2a9d8f", ls="-", lw=1.6, label=f"Lit Δt = {lit_ab:+.1f}±{err_ab:.0f} d")
            if err_ab > 0:
                ax3.axvspan(lit_ab - err_ab, lit_ab + err_ab, color="#2a9d8f", alpha=0.14)
        else:
            mag_lit = abs(float(known_delay_days))
            err_ab = float(known_delay_err_days) if (known_delay_err_days and np.isfinite(known_delay_err_days)) else 0.0
            for sgn, lbl in ((1.0, f"Lit |Δt| = {mag_lit:.1f} d"), (-1.0, None)):
                ax3.axvline(sgn * mag_lit, color="#2a9d8f", ls="-.", lw=1.4, label=lbl)
                if err_ab > 0:
                    ax3.axvspan(sgn * mag_lit - err_ab, sgn * mag_lit + err_ab, color="#2a9d8f", alpha=0.14)

    ax3.set_xlabel("Trial Time Delay Δt_AB (days, + means A leads B)", fontsize=8.8)
    ax3.set_ylabel("Δln L vs Uncoupled Null H0", fontsize=8.8)
    ax3.set_title(
        f"Static vs Microlensed GP Scan | τ_DRW={micro_res.tau_days:.0f} d, r_BA={micro_res.flux_ratio:.2f}",
        fontsize=9.2,
        fontweight="bold",
    )
    ax3.grid(alpha=0.25, linestyle="--")
    ax3.legend(loc="best", fontsize=7.1)

    fig.suptitle(f"{name} ({lens_source_id}) — {cohort_role}", fontsize=10.4, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_multi_image_quad_lightcurve(
    *,
    lens_source_id: int,
    gaia_obs_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    rubin_sources_df: pd.DataFrame | None = None,
    rubin_fp_df: pd.DataFrame | None = None,
    max_images: int = 4,
    gaia_bin_days: float = 2.0,
    gaia_mad_sigma: float = 4.5,
    match_radius_arcsec: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build an N-image (A, B, C, [D]) light curve + sky-plane astrometry table for a quad/triple lens.

    Orders clean GravLens components brightest-first by G magnitude (dropping any 5th faint galaxy bulge
    component when `max_images=4`, as in Q2237+0305) and computes tangent-plane (+E, +N) offsets in arcsec.
    """
    sub_comp = _filter_transit_split_components(
        comp_df[comp_df["lens_source_id"] == int(lens_source_id)].copy()
    )
    if "n_obs" in sub_comp.columns:
        sub_comp = sub_comp[sub_comp["n_obs"].fillna(0) >= 6].copy()
    if sub_comp.empty:
        return pd.DataFrame(columns=["mjd", "flux", "flux_err", "band", "component"]), pd.DataFrame()

    ordered = (
        sub_comp.sort_values(by=["g_mag", "g_flux"], ascending=[True, False], na_position="last")
        .head(max_images)
        .reset_index(drop=True)
    )
    labels = [chr(ord("A") + i) for i in range(len(ordered))]
    ordered["label"] = labels

    ra0 = float(ordered["ra"].mean())
    dec0 = float(ordered["dec"].mean())
    dx_arcsec, dy_arcsec = tangent_plane_offsets(
        ordered["ra"].to_numpy(dtype=float),
        ordered["dec"].to_numpy(dtype=float),
        ra0,
        dec0,
    )
    ordered["x_arcsec"] = dx_arcsec
    ordered["y_arcsec"] = dy_arcsec
    ordered["ra_ref"] = ra0
    ordered["dec_ref"] = dec0

    sub_obs = gaia_obs_df[gaia_obs_df["lens_source_id"] == int(lens_source_id)].copy()
    lc_parts: list[pd.DataFrame] = []
    for row in ordered.itertuples(index=False):
        lbl = str(row.label)
        cid = int(row.component_id)
        c_obs = sub_obs[sub_obs["component_id"] == cid].copy()
        if c_obs.empty and "source_id" in sub_obs.columns:
            c_obs = sub_obs[sub_obs["source_id"] == int(row.source_id)].copy()
        if c_obs.empty:
            continue

        cal_ok = c_obs["g_flux"].notna() & c_obs["g_flux_error"].notna() & (c_obs["g_flux_error"] > 0)
        if int(cal_ok.sum()) >= 5 or "raw_g_flux" not in c_obs.columns:
            use = c_obs.loc[cal_ok].copy()
            f_col, e_col = "g_flux", "g_flux_error"
        else:
            raw_ok = c_obs["raw_g_flux"].notna() & c_obs["raw_g_flux_error"].notna() & (c_obs["raw_g_flux_error"] > 0)
            use = c_obs.loc[raw_ok].copy()
            f_col, e_col = "raw_g_flux", "raw_g_flux_error"

        use = use[use["epoch"].notna()]
        if use.empty:
            continue
        raw_part = pd.DataFrame(
            {
                "mjd": use["epoch"].to_numpy(dtype=float) + GAIA_EPOCH_ZERO_MJD,
                "flux": use[f_col].to_numpy(dtype=float),
                "flux_err": use[e_col].to_numpy(dtype=float),
                "band": "Gaia_G",
                "component": lbl,
            }
        )
        binned_part = clean_and_bin_lightcurve(raw_part, mad_sigma=gaia_mad_sigma, bin_width_days=gaia_bin_days)
        if not binned_part.empty:
            lc_parts.append(binned_part)

    # Attach any matched Rubin forced photometry across A..D
    if (
        rubin_sources_df is not None
        and rubin_fp_df is not None
        and not rubin_sources_df.empty
        and not rubin_fp_df.empty
        and "lens_source_id" in rubin_sources_df.columns
    ):
        r_src = rubin_sources_df[rubin_sources_df["lens_source_id"] == int(lens_source_id)].copy()
        r_fp = rubin_fp_df[rubin_fp_df["lens_source_id"] == int(lens_source_id)].copy()
        if not r_src.empty and not r_fp.empty and "diaObjectId" in r_src.columns and "diaObjectId" in r_fp.columns:
            assoc = associate_alerts_to_components(r_src, ordered, match_radius_arcsec=match_radius_arcsec)
            obj_map = dict(
                zip(assoc["diaObjectId"].astype(str), assoc["matched_component_label"], strict=False)
            )
            f_col = "psfFlux" if "psfFlux" in r_fp.columns else "scienceFlux"
            e_col = "psfFluxErr" if f_col == "psfFlux" else "scienceFluxErr"
            if {f_col, e_col, "midpointMjdTai", "band"} <= set(r_fp.columns):
                r_fp["component"] = r_fp["diaObjectId"].astype(str).map(obj_map)
                valid_fp = (
                    r_fp[r_fp["component"].isin(labels)]
                    .rename(columns={"midpointMjdTai": "mjd", f_col: "flux", e_col: "flux_err"})
                    .dropna(subset=["mjd", "flux", "flux_err", "band"])
                )
                if not valid_fp.empty:
                    valid_fp = valid_fp.copy()
                    valid_fp["band"] = "LSST_" + valid_fp["band"].astype(str).str.strip()
                    rb = clean_and_bin_lightcurve(
                        valid_fp[["mjd", "flux", "flux_err", "band", "component"]],
                        mad_sigma=5.0,
                        bin_width_days=0.5,
                    )
                    if not rb.empty:
                        cnt = rb.groupby(["component", "band"])["mjd"].transform("count")
                        rb = rb[cnt >= 2]
                        if not rb.empty:
                            lc_parts.append(rb)

    full_lc = (
        pd.concat(lc_parts, ignore_index=True).sort_values("mjd").reset_index(drop=True)
        if lc_parts
        else pd.DataFrame(columns=["mjd", "flux", "flux_err", "band", "component"])
    )
    return full_lc, ordered


def render_quad_fermat_and_gp_panel(
    *,
    quad_lc: pd.DataFrame,
    gp_res: MultiImageQuadFitResult,
    sie_res: SIELensFitResult,
    lens_source_id: int,
    name: str,
    known_label: str,
    out_path: Path,
) -> Path:
    """Render 3-panel Joint N-Image Quad GP + SIE+Shear Fermat-Potential diagnostic figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=150)

    # Panel 1: Sky-plane SIE + Shear Critical Curve, Image Parities & Deflector Position
    span = max(float(np.max(np.hypot(sie_res.image_x_arcsec, sie_res.image_y_arcsec))) * 1.65, 1.4)
    gx = np.linspace(-span, span, 140)
    gy = np.linspace(-span, span, 140)
    xx, yy = np.meshgrid(gx, gy)
    jac_grid, _, _ = evaluate_jacobian_and_parity(xx.ravel(), yy.ravel(), sie_res.params)
    det_grid = (jac_grid[:, 0, 0] * jac_grid[:, 1, 1] - jac_grid[:, 0, 1] * jac_grid[:, 1, 0]).reshape(xx.shape)
    ax1.contour(xx, yy, det_grid, levels=[0.0], colors="#d90429", linewidths=1.4, linestyles="--")

    comp_colors = {"A": "#1d3557", "B": "#e63946", "C": "#2a9d8f", "D": "#7209b7"}
    for idx, lbl in enumerate(sie_res.image_labels):
        xi = float(sie_res.image_x_arcsec[idx])
        yi = float(sie_res.image_y_arcsec[idx])
        par = sie_res.parities[idx]
        mu_i = float(sie_res.magnifications[idx])
        mk = "o" if par == "MINIMUM" else "D"
        ax1.scatter(
            xi,
            yi,
            s=85,
            marker=mk,
            color=comp_colors.get(lbl, "#264653"),
            edgecolors="black",
            linewidths=0.9,
            zorder=5,
            label=f"{lbl}: {par[:3]} (μ={mu_i:+.1f})",
        )
        ax1.annotate(
            lbl,
            (xi, yi),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold",
        )

    ax1.scatter(
        sie_res.params.lens_x_arcsec,
        sie_res.params.lens_y_arcsec,
        marker="+",
        s=110,
        color="#fb8500",
        linewidths=2.0,
        zorder=6,
        label=f"Lens (θ_E={sie_res.params.theta_e_arcsec:.2f}'')",
    )
    ax1.scatter(
        sie_res.params.source_x_arcsec,
        sie_res.params.source_y_arcsec,
        marker="*",
        s=95,
        color="#ffb703",
        edgecolors="black",
        linewidths=0.6,
        zorder=6,
        label="Source β",
    )
    ax1.set_xlim(span, -span)  # Astronomy convention: East (+x) to the left
    ax1.set_ylim(-span, span)
    ax1.set_aspect("equal")
    ax1.set_xlabel("ΔRA cos(δ) [arcsec, E left]", fontsize=8.8)
    ax1.set_ylabel("ΔDec [arcsec, N up]", fontsize=8.8)
    ax1.set_title(
        f"SIE+γ Model | q={sie_res.params.axis_ratio_q:.2f}, γ={sie_res.params.shear_amp:.2f}, RMS={sie_res.astrometric_rms_mas:.1f} mas",
        fontsize=8.9,
        fontweight="bold",
    )
    ax1.grid(alpha=0.25, linestyle=":")
    ax1.legend(loc="best", fontsize=6.8)

    # Panel 2: Simultaneous N-Image Time-Shifted Light Curve Overlay
    gaia_lc = quad_lc[quad_lc["band"] == "Gaia_G"].copy()
    df_a = gaia_lc[gaia_lc["component"] == "A"]
    med_a = float(df_a["flux"].median()) if not df_a.empty else 1.0
    for lbl in gp_res.image_labels:
        sub = gaia_lc[gaia_lc["component"] == lbl].sort_values("mjd")
        if sub.empty:
            continue
        dt_shift = 0.0 if lbl == "A" else float(gp_res.delays_vs_a_days.get(f"A{lbl}", 0.0))
        r_scale = 1.0 if lbl == "A" else max(float(gp_res.flux_ratios_vs_a.get(lbl, 1.0)), 0.08)
        f_vals = sub["flux"].to_numpy(dtype=float)
        e_vals = sub["flux_err"].to_numpy(dtype=float)
        med_lbl = float(np.median(f_vals))
        f_scaled = (f_vals - med_lbl) / r_scale + med_a
        lbl_str = f"{lbl} (N={len(sub)})" if lbl == "A" else f"{lbl} ({-dt_shift:+.1f} d, r={r_scale:.2f})"
        ax2.errorbar(
            sub["mjd"].to_numpy(dtype=float) - dt_shift,
            f_scaled,
            yerr=e_vals / r_scale,
            fmt="o" if lbl == "A" else "s",
            ms=3.8,
            color=comp_colors.get(lbl, "#333333"),
            alpha=0.84,
            elinewidth=0.8,
            label=lbl_str,
        )
    ax2.set_xlabel("Shifted Gaia MJD (t − Δt_AX)", fontsize=8.8)
    ax2.set_ylabel("Scaled Gaia G Flux (e⁻ / s, matched to A)", fontsize=8.8)
    ax2.set_title(
        f"Joint {len(gp_res.image_labels)}-Image GP ({gp_res.best_model.replace('_QUAD', '')}, ΔBIC={gp_res.delta_bic:+.1f})",
        fontsize=8.9,
        fontweight="bold",
    )
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="best", fontsize=7.0)

    # Panel 3: Conditional Multi-Delay Profile LogL vs SIE+Shear Fermat Predictions
    pair_colors = {"AB": "#e63946", "AC": "#2a9d8f", "AD": "#7209b7"}
    for pair_key, prof in gp_res.conditional_profile_ll.items():
        dt_fit = gp_res.delays_vs_a_days[pair_key]
        dt_err = gp_res.delay_errs_vs_a_days[pair_key]
        c_line = pair_colors.get(pair_key, "#1d3557")
        ax3.plot(
            gp_res.delay_grid,
            prof,
            lw=1.55,
            color=c_line,
            label=f"GP Δt_{pair_key} = {dt_fit:+.1f}±{dt_err:.1f} d",
        )
        ax3.axvline(dt_fit, color=c_line, ls="--", lw=1.1, alpha=0.85)
        sie_pred = sie_res.predicted_delays_vs_a_days.get(pair_key, float("nan"))
        if np.isfinite(sie_pred) and gp_res.delay_grid[0] <= sie_pred <= gp_res.delay_grid[-1]:
            ax3.axvline(
                sie_pred,
                color=c_line,
                ls=":",
                lw=1.6,
                alpha=0.9,
                label=f"SIE Δt_{pair_key} (H0=70) = {sie_pred:+.1f} d",
            )

    ax3.axhline(0.0, color="gray", ls=":", lw=0.9)
    ax3.set_xlabel("Trial Time Delay Δt_AX (days, + means A leads X)", fontsize=8.8)
    ax3.set_ylabel("Conditional Δln L vs Null H0", fontsize=8.8)
    ax3.set_title(
        f"Multi-Delay Posteriors vs SIE Fermat | τ_DRW={gp_res.tau_days:.0f} d",
        fontsize=8.9,
        fontweight="bold",
    )
    ax3.grid(alpha=0.25, linestyle="--")
    ax3.legend(loc="best", fontsize=6.7)

    fig.suptitle(f"{known_label} — {name} ({lens_source_id})", fontsize=10.4, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_h0_hierarchy_summary_panel(
    *,
    env_df: pd.DataFrame,
    hier_res: object,
    slope_tracks: dict[str, dict[str, np.ndarray]],
    out_path: Path,
) -> Path:
    """Render 4-panel EPL + Legacy DR10 kappa_ext + Hierarchical (H_0, mu_{gamma'}) cosmology figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2), dpi=160)
    ax_env, ax_slope = axes[0, 0], axes[0, 1]
    ax_2d, ax_h0 = axes[1, 0], axes[1, 1]

    # Panel A: Legacy Survey DR10 120" External Convergence kappa_ext across Lenses vs Control Fields
    ctrl_sub = env_df[env_df["is_control"].astype(bool) & env_df["has_dr10_coverage"].astype(bool)]
    lens_sub = env_df[~env_df["is_control"].astype(bool)].sort_values("kappa_ext_mean", ascending=True)

    if not ctrl_sub.empty:
        ctrl_vals = ctrl_sub["kappa_ext_mean"].to_numpy(dtype=float)
        c_p16, c_p84 = np.percentile(ctrl_vals, [16, 84])
        ax_env.axvspan(c_p16, c_p84, color="#a8dadc", alpha=0.45, label=f"16 DR10 Controls 16–84% ([{c_p16:+.03f}, {c_p84:+.03f}])")
    ax_env.axvline(0.0, color="#457b9d", ls="--", lw=1.1)

    y_pos = np.arange(len(lens_sub))
    k_means = lens_sub["kappa_ext_mean"].to_numpy(dtype=float)
    k_sigs = lens_sub["kappa_ext_sigma"].to_numpy(dtype=float)
    colors_env = ["#d62828" if v >= 0.065 else ("#f77f00" if v >= 0.025 else "#1d3557") for v in k_means]
    for yi, km, ks, col, row_e in zip(y_pos, k_means, k_sigs, colors_env, lens_sub.itertuples(index=False), strict=True):
        has_cov = bool(row_e.has_dr10_coverage)
        ax_env.errorbar(
            km,
            yi,
            xerr=ks,
            fmt="o" if has_cov else "s",
            color=col if has_cov else "#8d99ae",
            ecolor=col if has_cov else "#8d99ae",
            ms=6.5,
            lw=1.5,
            capsize=3,
        )
        n_txt = f"N120={int(row_e.n_gal_120)}, N45={int(row_e.n_gal_45)}" if has_cov else "no DR10"
        ax_env.annotate(
            f"  {km:+.03f}±{ks:.03f} ({n_txt})",
            (km + ks, yi),
            va="center",
            fontsize=7.3,
            color="#222222",
        )
    ax_env.set_yticks(y_pos)
    ax_env.set_yticklabels(lens_sub["name"].astype(str).tolist(), fontsize=8.3)
    ax_env.set_xlim(-0.09, max(0.56, float(np.max(k_means + k_sigs)) + 0.23))
    ax_env.set_xlabel("External Convergence κ_ext (DESI Legacy DR10 R ∈ [3.5'', 120''])", fontsize=9.0)
    ax_env.set_title("A. Legacy DR10 120'' Galaxy-Group Convergence κ_ext", fontsize=9.6, fontweight="bold")
    ax_env.grid(alpha=0.25, linestyle=":")
    ax_env.legend(loc="lower right", fontsize=7.5)

    # Panel B: Radial Power-Law Density Slope gamma' + (1 - kappa_ext) Degeneracy Track
    track_palette = ["#e63946", "#1d3557", "#2a9d8f"]
    for idx_t, (lbl_t, tr) in enumerate(slope_tracks.items()):
        col_t = track_palette[idx_t % len(track_palette)]
        g_arr = tr["gamma_grid"]
        ax_slope.plot(g_arr, tr["h0_nokappa"], ls=":", lw=1.5, color=col_t, alpha=0.65, label=f"{lbl_t} (κ_ext=0)")
        ax_slope.plot(g_arr, tr["h0_kappadr10"], ls="-", lw=2.2, color=col_t, label=f"{lbl_t} (DR10 κ_ext={tr['kappa_ext']:+.03f})")
    ax_slope.axhspan(67.4 - 0.5, 67.4 + 0.5, color="#457b9d", alpha=0.25, label="Planck 2018 (67.4±0.5)")
    ax_slope.axhspan(73.0 - 1.0, 73.0 + 1.0, color="#e9c46a", alpha=0.35, label="SH0ES (73.0±1.0)")
    ax_slope.axvline(2.0, color="gray", ls="--", lw=1.0, label="Isothermal (γ'=2.0)")
    ax_slope.set_ylim(30.0, 148.0)
    ax_slope.set_xlabel("3D Mass-Density Power-Law Slope γ'  [ρ(r) ∝ r^(−γ')]", fontsize=9.0)
    ax_slope.set_ylabel("Implied H0 [km s⁻¹ Mpc⁻¹]", fontsize=9.0)
    ax_slope.set_title("B. EPL Mass-Slope γ' & Mass-Sheet (1 − κ_ext) Scaling", fontsize=9.6, fontweight="bold")
    ax_slope.grid(alpha=0.25, linestyle="--")
    ax_slope.legend(loc="upper left", fontsize=7.1, ncol=2)

    # Panel C: Joint 2D Hierarchical (H_0, mu_{gamma'}) Posterior Contours
    h_grid = hier_res.h0_grid
    u_grid = hier_res.mu_gamma_grid
    # Convert 2D log posterior relative to peak into 68.3% (-1.15) and 95.4% (-3.09) Delta ln P levels
    HH, UU = np.meshgrid(h_grid, u_grid, indexing="ij")
    ax_2d.contourf(
        HH,
        UU,
        hier_res.log_post_2d_slacs_prior,
        levels=[-3.09, -1.15, 0.0],
        colors=["#a8dadc", "#457b9d"],
        alpha=0.75,
    )
    ax_2d.contour(
        HH,
        UU,
        hier_res.log_post_2d_slacs_prior,
        levels=[-3.09, -1.15],
        colors="#1d3557",
        linewidths=1.5,
    )
    ax_2d.contour(
        HH,
        UU,
        hier_res.log_post_2d_flat_prior,
        levels=[-3.09, -1.15],
        colors="#e63946",
        linestyles="--",
        linewidths=1.35,
    )
    ax_2d.axvline(67.4, color="#2a9d8f", ls=":", lw=1.4, label="Planck 67.4")
    ax_2d.axvline(73.0, color="#f4a261", ls="-.", lw=1.4, label="SH0ES 73.0")
    ax_2d.axhline(2.0, color="gray", ls=":", lw=1.0)
    ax_2d.scatter(
        [hier_res.h0_slacs_median],
        [hier_res.mu_gamma_slacs_median],
        marker="*",
        s=130,
        color="#ffb703",
        edgecolors="black",
        zorder=6,
        label=f"Joint EPL+κ_ext ({hier_res.h0_slacs_median:.1f}, μ_γ'={hier_res.mu_gamma_slacs_median:.2f})",
    )
    ax_2d.set_xlim(45.0, 110.0)
    ax_2d.set_ylim(u_grid[0], u_grid[-1])
    ax_2d.set_xlabel("Hubble Constant H0 [km s⁻¹ Mpc⁻¹]", fontsize=9.0)
    ax_2d.set_ylabel("Population Mean Power-Law Slope μ_γ'", fontsize=9.0)
    ax_2d.set_title("C. Joint (H0, μ_γ') Posterior (Solid: SLACS Prior, Dashed: Flat μ_γ')", fontsize=9.6, fontweight="bold")
    ax_2d.grid(alpha=0.25, linestyle=":")
    ax_2d.legend(loc="upper left", fontsize=7.4)

    # Panel D: Individual Lens H0 Posteriors vs Combined Hierarchical Posterior
    indiv_colors = [
        "#264653",
        "#e76f51",
        "#2a9d8f",
        "#6a4c93",
        "#f4a261",
        "#1982c4",
        "#8ac926",
        "#ff595e",
        "#b56576",
        "#355070",
        "#00a896",
    ]
    active_idx = 0
    for sp in hier_res.lens_posteriors:
        if not sp.in_h0_hierarchy or sp.n_delays == 0:
            continue
        col_i = indiv_colors[active_idx % len(indiv_colors)]
        active_idx += 1
        err_lo = sp.h0_median - sp.h0_p16
        err_hi = sp.h0_p84 - sp.h0_median
        ax_h0.plot(
            h_grid,
            sp.posterior_h0_epl_kappadr10 / max(float(np.max(sp.posterior_h0_epl_kappadr10)), 1e-12) * 0.62,
            lw=1.35,
            alpha=0.82,
            color=col_i,
            label=f"{sp.known_label} ({sp.h0_median:.1f} +{err_hi:.1f}/−{err_lo:.1f})",
        )

    ax_h0.plot(
        h_grid,
        hier_res.h0_marginal_sie_nokappa / max(float(np.max(hier_res.h0_marginal_sie_nokappa)), 1e-12),
        color="#8d99ae",
        ls=":",
        lw=1.8,
        label=(
            f"Naive Joint SIE (γ'=2, κ_ext=0): {hier_res.h0_sie_nokappa_median:.1f} "
            f"+{hier_res.h0_sie_nokappa_p84 - hier_res.h0_sie_nokappa_median:.1f}/"
            f"−{hier_res.h0_sie_nokappa_median - hier_res.h0_sie_nokappa_p16:.1f}"
        ),
    )
    ax_h0.plot(
        h_grid,
        hier_res.h0_marginal_flat_prior / max(float(np.max(hier_res.h0_marginal_flat_prior)), 1e-12),
        color="#e63946",
        ls="--",
        lw=2.0,
        label=(
            f"Joint EPL+κ_ext (Flat μ_γ'): {hier_res.h0_flat_median:.1f} "
            f"+{hier_res.h0_flat_p84 - hier_res.h0_flat_median:.1f}/"
            f"−{hier_res.h0_flat_median - hier_res.h0_flat_p16:.1f}"
        ),
    )
    ax_h0.plot(
        h_grid,
        hier_res.h0_marginal_slacs_prior / max(float(np.max(hier_res.h0_marginal_slacs_prior)), 1e-12),
        color="#1d3557",
        ls="-",
        lw=2.6,
        label=(
            f"Joint EPL+κ_ext (SLACS μ_γ'): {hier_res.h0_slacs_median:.1f} "
            f"+{hier_res.h0_slacs_p84 - hier_res.h0_slacs_median:.1f}/"
            f"−{hier_res.h0_slacs_median - hier_res.h0_slacs_p16:.1f}"
        ),
    )
    ax_h0.fill_between(
        h_grid,
        0.0,
        hier_res.h0_marginal_slacs_prior / max(float(np.max(hier_res.h0_marginal_slacs_prior)), 1e-12),
        color="#457b9d",
        alpha=0.22,
    )
    ax_h0.axvspan(67.4 - 0.5, 67.4 + 0.5, color="#2a9d8f", alpha=0.20)
    ax_h0.axvspan(73.0 - 1.0, 73.0 + 1.0, color="#f4a261", alpha=0.22)
    ax_h0.set_xlim(30.0, 120.0)
    ax_h0.set_ylim(0.0, 1.12)
    ax_h0.set_xlabel("Hubble Constant H0 [km s⁻¹ Mpc⁻¹]", fontsize=9.0)
    ax_h0.set_ylabel("Peak-Normalized Posterior Density", fontsize=9.0)
    ax_h0.set_title("D. Individual & Hierarchical Blind Gaia+Rubin H0 Posteriors", fontsize=9.6, fontweight="bold")
    ax_h0.grid(alpha=0.25, linestyle="--")
    ax_h0.legend(loc="upper right", fontsize=7.0)

    fig.suptitle(
        "Power-Law (EPL + Shear) + DESI Legacy DR10 Group Convergence (κ_ext) Hierarchical H0 Inference",
        fontsize=11.2,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
