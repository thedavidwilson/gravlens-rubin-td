"""Diagnostic visualization helpers for Gaia DR4 2014-2020 epoch time-delay inference."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from gravlens_rubin.astrometry import associate_alerts_to_components
from gravlens_rubin.drw_model import (
    TimeDelayFitResult,
    clean_and_bin_lightcurve,
    predict_microlensing_component,
)
from gravlens_rubin.io_gaia import _filter_transit_split_components, prepare_gaia_epoch_lightcurve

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
