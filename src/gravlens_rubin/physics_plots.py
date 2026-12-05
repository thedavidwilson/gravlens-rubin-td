"""Diagnostic visualization helpers for Gaia DR4 2014-2020 epoch time-delay inference."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from gravlens_rubin.drw_model import TimeDelayFitResult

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
