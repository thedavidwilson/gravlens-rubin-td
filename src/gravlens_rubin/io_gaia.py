"""ESA Gaia DR4 GravLens TAP ADQL client and multiplet geometry builder.

Targets the verified Gaia DR4 GravLens schema (arXiv:2612.05683v1):
- gaiadr4.grav_lens_component
- gaiadr4.grav_lens_combination
- gaiadr4.grav_lens_observation
- gaiadr4.grav_lens_redshift
"""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from gravlens_rubin.config import GaiaConfig

GRAVLENS_COMPONENT_COLUMNS = [
    "lens_source_id",
    "source_id",
    "designation",
    "name",
    "flag",
    "n_components",
    "component_id",
    "n_obs",
    "component_flag",
    "ra",
    "ra_std",
    "dec",
    "dec_std",
    "g_flux",
    "g_flux_error",
    "g_mag",
    "g_mag_std",
    "bp_flux",
    "bp_flux_error",
    "rp_flux",
    "rp_flux_error",
    "matched_source_id",
    "matched_distance",
    "hesiod_score_mean",
    "hesiod_score_mode",
    "hesiod_score_std",
    "is_quasar",
]

# Gaia DR4 epoch zero-point: JD 2455197.5 = MJD 55197.0 (2010-01-01T00:00:00 TCB)
GAIA_EPOCH_ZERO_MJD = 55197.0

GRAVLENS_OBSERVATION_COLUMNS = [
    "lens_source_id",
    "source_id",
    "transit_id",
    "component_id",
    "observation_id",
    "ra",
    "ra_error",
    "dec",
    "dec_error",
    "g_flux",
    "g_flux_error",
    "g_mag",
    "bp_flux",
    "bp_flux_error",
    "bp_flag",
    "rp_flux",
    "rp_flux_error",
    "rp_flag",
    "raw_g_flux",
    "raw_g_flux_error",
    "raw_g_mag",
    "epoch",
]


@dataclass(frozen=True)
class SkyField:
    """Named sky box (e.g., Vera C. Rubin Observatory Deep Drilling Field)."""

    name: str
    ra_deg: float
    dec_deg: float
    half_width_deg: float = 1.8


# Vera C. Rubin Observatory 5 primary Deep Drilling Fields (LSST DDFs)
RUBIN_DDF_FIELDS: tuple[SkyField, ...] = (
    SkyField("ECDFS", 53.125, -27.808, 1.8),
    SkyField("COSMOS", 150.119, 2.206, 1.8),
    SkyField("ELAIS-S1", 9.450, -44.000, 1.8),
    SkyField("XMM-LSS", 35.710, -4.750, 1.8),
    SkyField("EDFS", 61.240, -48.420, 2.2),
)

# Expanded Rubin-active Southern footprint (wide DDF surrounds + active Southern autumn strips)
RUBIN_EXPANDED_SOUTH_FIELDS: tuple[SkyField, ...] = (
    SkyField("EDFS-WIDE", 61.240, -48.420, 5.0),
    SkyField("ELAIS-S1-WIDE", 9.450, -44.000, 5.0),
    SkyField("ECDFS-WIDE", 53.125, -27.808, 5.0),
    SkyField("XMM-LSS-WIDE", 35.710, -4.750, 5.0),
    SkyField("COSMOS-WIDE", 150.119, 2.206, 4.0),
    SkyField("SOUTH-AUTUMN-1", 322.000, -18.000, 7.0),
    SkyField("SOUTH-AUTUMN-2", 340.000, -10.000, 7.0),
)

# Wider Southern Wide-Fast-Deep (WFD) regions outside Sweep #3 boxes (SGP, Fornax, Stripe 82, Aquarius, Indus)
RUBIN_WIDE_WFD_SOUTH_FIELDS: tuple[SkyField, ...] = (
    SkyField("WFD-AQUARIUS-CAP", 308.000, -15.000, 7.5),
    SkyField("WFD-SGP-WEST", 352.000, -30.000, 8.5),
    SkyField("WFD-SGP-EAST", 22.000, -28.000, 8.5),
    SkyField("WFD-CETUS-S82", 18.000, -4.000, 7.5),
    SkyField("WFD-FORNAX-BRIDGE", 46.000, -37.000, 7.0),
    SkyField("WFD-INDUS-GRUS", 326.000, -43.000, 8.0),
)

# Eight compact Southern Extragalactic Caps (pure positive ra/dec index ranges, <=1800 deg^2 each, stepping around LMC/SMC)
SOUTHERN_EXTRAGALACTIC_SECTORS: tuple[tuple[str, str], ...] = (
    ("SGC-WEST-NORTH", "c.ra BETWEEN 305.0 AND 360.0 AND c.dec BETWEEN -28.0 AND 5.0"),
    ("SGC-WEST-SOUTH", "c.ra BETWEEN 305.0 AND 360.0 AND c.dec BETWEEN -62.0 AND -28.0"),
    ("SGC-EAST-NORTH", "c.ra BETWEEN 0.0 AND 72.0 AND c.dec BETWEEN -28.0 AND 5.0"),
    ("SGC-EAST-SOUTH", "c.ra BETWEEN 0.0 AND 72.0 AND c.dec BETWEEN -62.0 AND -28.0"),
    ("SGC-POLAR-WEST", "c.ra BETWEEN 295.0 AND 360.0 AND c.dec BETWEEN -88.0 AND -62.0"),
    ("SGC-POLAR-EAST", "c.ra BETWEEN 20.0 AND 68.0 AND c.dec BETWEEN -88.0 AND -62.0"),
    ("NGC-SOUTH-WEST", "c.ra BETWEEN 145.0 AND 185.0 AND c.dec BETWEEN -32.0 AND 5.0"),
    ("NGC-SOUTH-EAST", "c.ra BETWEEN 185.0 AND 225.0 AND c.dec BETWEEN -32.0 AND 5.0"),
)


def _fields_where_clause(fields: list[SkyField] | tuple[SkyField, ...]) -> str:
    boxes: list[str] = []
    for f in fields:
        cos_dec = max(float(np.cos(np.deg2rad(f.dec_deg))), 0.1)
        dra = f.half_width_deg / cos_dec
        ra_min = f.ra_deg - dra
        ra_max = f.ra_deg + dra
        dec_min = max(f.dec_deg - f.half_width_deg, -90.0)
        dec_max = min(f.dec_deg + f.half_width_deg, 90.0)
        boxes.append(
            f"(c.ra BETWEEN {ra_min:.4f} AND {ra_max:.4f} "
            f"AND c.dec BETWEEN {dec_min:.4f} AND {dec_max:.4f})"
        )
    return "(" + " OR ".join(boxes) + ")"


def build_gravlens_adql(
    cfg: GaiaConfig,
    *,
    limit: int | None = None,
    fields: list[SkyField] | tuple[SkyField, ...] | None = None,
    min_hesiod_score: float | None = None,
    quasars_only: bool = False,
) -> str:
    """Build a fast TAP-indexed ADQL query on gaiadr4.grav_lens_component.

    Avoids full-table ORDER BY and upfront multi-million-row JOINs so ESA Gaia DR4 TAP
    returns within a few seconds; redshift and spectral-similarity tables are joined
    afterwards via fast indexed `IN (...)` lookups.
    """
    row_limit = limit if limit is not None else cfg.query_limit
    select_cols = ",\n    ".join(f"c.{col}" for col in GRAVLENS_COMPONENT_COLUMNS)
    clauses = [
        f"c.dec BETWEEN {cfg.dec_min_deg:.4f} AND {cfg.dec_max_deg:.4f}",
        f"c.n_components BETWEEN {int(cfg.min_components)} AND {int(cfg.max_components)}",
        f"c.g_mag BETWEEN {cfg.g_mag_min:.2f} AND {cfg.g_mag_max:.2f}",
        f"c.n_obs >= {int(cfg.min_n_obs)}",
    ]
    if fields:
        clauses.append(_fields_where_clause(fields))
    if min_hesiod_score is not None:
        clauses.append(f"c.hesiod_score_mean >= {min_hesiod_score:.4f}")
    if quasars_only:
        clauses.append("c.is_quasar = 'true'")

    where_sql = "\n  AND ".join(clauses)
    return f"""SELECT TOP {int(row_limit)}
    {select_cols}
FROM gaiadr4.grav_lens_component AS c
WHERE {where_sql}"""


def build_quad_gravlens_adql(
    *,
    sector_where: str,
    limit: int = 800,
    min_components: int = 3,
    max_components: int = 6,
    g_mag_min: float = 16.0,
    g_mag_max: float = 21.3,
    min_n_obs: int = 12,
    hesiod_mode: str = "scored",
    min_hesiod_score: float = 0.35,
) -> str:
    """Build sector-indexed ADQL query for Southern 3- to 6-component GravLens quad/triple systems."""
    select_cols = ",\n    ".join(f"c.{col}" for col in GRAVLENS_COMPONENT_COLUMNS)
    clauses = [
        f"({sector_where})",
        f"c.n_components BETWEEN {int(min_components)} AND {int(max_components)}",
        "c.flag = 0",
        "c.is_quasar = 'true'",
        f"c.g_mag BETWEEN {g_mag_min:.2f} AND {g_mag_max:.2f}",
        f"c.n_obs >= {int(min_n_obs)}",
    ]
    if hesiod_mode == "scored":
        clauses.append(f"c.hesiod_score_mean >= {min_hesiod_score:.4f}")
    # Note: omit `IS NULL` predicate in TAP to avoid full-table scans; rely on `n_components BETWEEN 4 AND 6` instead!
    where_sql = "\n  AND ".join(clauses)
    return f"""SELECT TOP {int(limit)}
    {select_cols}
FROM gaiadr4.grav_lens_component AS c
WHERE {where_sql}"""


def build_compact_double_gravlens_adql(
    *,
    limit: int = 4500,
    dec_max_deg: float = 5.0,
    g_mag_min: float = 16.2,
    g_mag_max: float = 20.50,
    min_n_obs: int = 28,
    component_id: int | None = 2,
    require_is_quasar: bool = False,
    min_g_mag_std: float | None = None,
    min_hesiod_score: float | None = None,
) -> str:
    """Build fast single-table AND-only B-tree ADQL query for Southern n_components = 2 seeds."""
    select_cols = ",\n    ".join(f"c.{col}" for col in GRAVLENS_COMPONENT_COLUMNS)
    clauses = [
        "c.n_components = 2",
        "c.flag = 0",
        "c.component_flag = 0",
        f"c.dec <= {float(dec_max_deg):.4f}",
        f"c.g_mag BETWEEN {float(g_mag_min):.2f} AND {float(g_mag_max):.2f}",
        f"c.n_obs >= {int(min_n_obs)}",
    ]
    if component_id is not None:
        clauses.append(f"c.component_id = {int(component_id)}")
    if require_is_quasar:
        clauses.append("c.is_quasar = 'true'")
    if min_g_mag_std is not None:
        clauses.append(f"c.g_mag_std >= {float(min_g_mag_std):.4f}")
    if min_hesiod_score is not None:
        clauses.append(f"c.hesiod_score_mean >= {float(min_hesiod_score):.4f}")
    where_sql = "\n  AND ".join(clauses)
    return f"""SELECT TOP {int(limit)}
    {select_cols}
FROM gaiadr4.grav_lens_component AS c
WHERE {where_sql}"""


def build_compact_double_count_adql(
    *,
    dec_max_deg: float = 5.0,
    g_mag_min: float = 16.2,
    g_mag_max: float = 20.50,
    min_n_obs: int = 28,
    component_id: int | None = 2,
    require_is_quasar: bool = False,
    min_g_mag_std: float | None = None,
    min_hesiod_score: float | None = None,
) -> str:
    """Build matching COUNT(*) completeness audit query for build_compact_double_gravlens_adql."""
    clauses = [
        "c.n_components = 2",
        "c.flag = 0",
        "c.component_flag = 0",
        f"c.dec <= {float(dec_max_deg):.4f}",
        f"c.g_mag BETWEEN {float(g_mag_min):.2f} AND {float(g_mag_max):.2f}",
        f"c.n_obs >= {int(min_n_obs)}",
    ]
    if component_id is not None:
        clauses.append(f"c.component_id = {int(component_id)}")
    if require_is_quasar:
        clauses.append("c.is_quasar = 'true'")
    if min_g_mag_std is not None:
        clauses.append(f"c.g_mag_std >= {float(min_g_mag_std):.4f}")
    if min_hesiod_score is not None:
        clauses.append(f"c.hesiod_score_mean >= {float(min_hesiod_score):.4f}")
    where_sql = "\n  AND ".join(clauses)
    return f"""SELECT COUNT(*) AS n_total
FROM gaiadr4.grav_lens_component AS c
WHERE {where_sql}"""


def build_single_quasar_control_adql(
    cfg: GaiaConfig,
    *,
    limit: int = 100,
    fields: list[SkyField] | tuple[SkyField, ...] | None = RUBIN_DDF_FIELDS,
    min_hesiod_score: float | None = None,
    g_mag_min: float = 18.0,
    g_mag_max: float = 21.2,
    min_n_obs: int = 11,
) -> str:
    """Build ADQL query for isolated single quasars (n_components = 1) as an FPR control sample."""
    select_cols = ",\n    ".join(f"c.{col}" for col in GRAVLENS_COMPONENT_COLUMNS)
    clauses = [
        f"c.dec BETWEEN {cfg.dec_min_deg:.4f} AND {cfg.dec_max_deg:.4f}",
        "c.n_components = 1",
        "c.is_quasar = 'true'",
        f"c.g_mag BETWEEN {g_mag_min:.2f} AND {g_mag_max:.2f}",
        f"c.n_obs >= {int(min_n_obs)}",
    ]
    if min_hesiod_score is not None:
        clauses.append(f"c.hesiod_score_mean >= {min_hesiod_score:.4f}")
    if fields:
        clauses.append(_fields_where_clause(fields))
    where_sql = "\n  AND ".join(clauses)
    return f"""SELECT TOP {int(limit)}
    {select_cols}
FROM gaiadr4.grav_lens_component AS c
WHERE {where_sql}"""


def build_gravlens_by_source_ids_adql(source_ids: list[int]) -> str:
    """Fetch GravLens components matching a list of GravLens component source_ids."""
    if not source_ids:
        raise ValueError("source_ids must be non-empty.")
    id_list = ", ".join(str(int(sid)) for sid in source_ids)
    select_cols = ",\n    ".join(GRAVLENS_COMPONENT_COLUMNS)
    return f"""SELECT
    {select_cols}
FROM gaiadr4.grav_lens_component
WHERE source_id IN ({id_list})"""


def build_gravlens_by_lens_ids_adql(lens_source_ids: list[int]) -> str:
    """Fetch ALL sibling components for a set of lens_source_id values."""
    if not lens_source_ids:
        raise ValueError("lens_source_ids must be non-empty.")
    id_list = ", ".join(str(int(sid)) for sid in lens_source_ids)
    select_cols = ",\n    ".join(GRAVLENS_COMPONENT_COLUMNS)
    return f"""SELECT
    {select_cols}
FROM gaiadr4.grav_lens_component
WHERE lens_source_id IN ({id_list})"""


def build_gravlens_redshifts_adql(source_ids: list[int]) -> str:
    """Fetch Gaia DR4 GravLens QSOC/UGC redshifts for selected component source_ids."""
    if not source_ids:
        raise ValueError("source_ids must be non-empty.")
    id_list = ", ".join(str(int(sid)) for sid in source_ids)
    return f"""SELECT
    source_id,
    redshift_qsoc,
    redshift_qsoc_prob,
    redshift_ugc
FROM gaiadr4.grav_lens_redshift
WHERE source_id IN ({id_list})"""


def build_gravlens_combination_adql(lens_source_ids: list[int]) -> str:
    """Fetch pairwise BP/RP spectral similarity metrics for selected GravLens systems."""
    if not lens_source_ids:
        raise ValueError("lens_source_ids must be non-empty.")
    id_list = ", ".join(str(int(sid)) for sid in lens_source_ids)
    return f"""SELECT
    lens_source_id,
    name,
    flag,
    n_components,
    components,
    chi2r,
    dof,
    gof,
    wasserstein_distance
FROM gaiadr4.grav_lens_combination
WHERE lens_source_id IN ({id_list})"""


def build_gravlens_observations_adql(lens_source_id: int) -> str:
    """Fetch Gaia DR4 2014-2020 transit-level epoch photometry for one GravLens multiplet."""
    select_cols = ",\n    ".join(GRAVLENS_OBSERVATION_COLUMNS)
    return f"""SELECT
    {select_cols}
FROM gaiadr4.grav_lens_observation
WHERE lens_source_id = {int(lens_source_id)}"""


def build_gravlens_observations_batch_adql(lens_source_ids: list[int]) -> str:
    """Fetch Gaia DR4 2014-2020 transit-level epoch photometry for a batch of GravLens multiplets."""
    if not lens_source_ids:
        raise ValueError("lens_source_ids must be non-empty.")
    id_list = ", ".join(str(int(sid)) for sid in lens_source_ids)
    select_cols = ",\n    ".join(GRAVLENS_OBSERVATION_COLUMNS)
    return f"""SELECT
    {select_cols}
FROM gaiadr4.grav_lens_observation
WHERE lens_source_id IN ({id_list})"""


def prepare_gaia_epoch_lightcurve(
    obs_df: pd.DataFrame,
    components_df: pd.DataFrame,
    lens_source_id: int,
    *,
    use_raw_fallback: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Map Gaia DR4 transit observations for a multiplet onto Components A & B and compute variability metrics.

    Computes `mjd = epoch + 55197.0` and the exact `arXiv:2612.05683v1` Section 5 variability
    diagnostics (`minvar` and `dlogvar`), plus the sign factor mapping our brightest-first `(A, B)`
    convention onto `arXiv:2612.05683v1` Table 3's `(source_id_1 < source_id_2)` ordering.
    """
    comp_grp = components_df[components_df["lens_source_id"] == int(lens_source_id)].copy()
    comp_grp = _filter_transit_split_components(comp_grp)
    if len(comp_grp) < 2:
        return pd.DataFrame(columns=["mjd", "flux", "flux_err", "band", "component"]), {
            "lens_source_id": int(lens_source_id),
            "status": "INSUFFICIENT_COMPONENTS",
        }

    ordered = comp_grp.sort_values(
        by=["g_mag", "g_flux"], ascending=[True, False], na_position="last"
    ).reset_index(drop=True)
    comp_a = ordered.iloc[0]
    comp_b = ordered.iloc[1]
    sid_a = int(comp_a["source_id"])
    sid_b = int(comp_b["source_id"])
    cid_a = int(comp_a["component_id"])
    cid_b = int(comp_b["component_id"])
    # In arXiv:2612.05683v1, pairs have source_id_1 < source_id_2 and shift source_id_1 by +Delta_t
    id12_sign = 1 if sid_a < sid_b else -1

    sub_obs = obs_df[obs_df["lens_source_id"] == int(lens_source_id)].copy()
    if sub_obs.empty:
        return pd.DataFrame(columns=["mjd", "flux", "flux_err", "band", "component"]), {
            "lens_source_id": int(lens_source_id),
            "source_id_a": sid_a,
            "source_id_b": sid_b,
            "component_id_a": cid_a,
            "component_id_b": cid_b,
            "ab_to_id12_sign": id12_sign,
            "status": "NO_OBSERVATIONS",
        }

    rows: list[pd.DataFrame] = []
    stats: dict[str, float] = {}
    for label, sid in (("A", sid_a), ("B", sid_b)):
        c_obs = sub_obs[sub_obs["source_id"] == sid].copy()
        if c_obs.empty:
            stats[f"n_raw_{label.lower()}"] = 0
            stats[f"frac_var_{label.lower()}"] = float("nan")
            stats[f"excess_var_{label.lower()}"] = float("nan")
            continue

        cal_valid = c_obs["g_flux"].notna() & c_obs["g_flux_error"].notna() & (c_obs["g_flux_error"] > 0)
        if int(cal_valid.sum()) >= 5 or not use_raw_fallback or "raw_g_flux" not in c_obs.columns:
            use_df = c_obs.loc[cal_valid].copy()
            flux_col, err_col, flux_source = "g_flux", "g_flux_error", "calibrated_g"
        else:
            raw_valid = (
                c_obs["raw_g_flux"].notna()
                & c_obs["raw_g_flux_error"].notna()
                & (c_obs["raw_g_flux_error"] > 0)
            )
            use_df = c_obs.loc[raw_valid].copy()
            flux_col, err_col, flux_source = "raw_g_flux", "raw_g_flux_error", "raw_vpu_g"

        use_df = use_df[use_df["epoch"].notna()].copy()
        stats[f"n_raw_{label.lower()}"] = int(len(use_df))
        stats[f"flux_source_{label.lower()}"] = flux_source  # type: ignore[assignment]
        if use_df.empty:
            stats[f"frac_var_{label.lower()}"] = float("nan")
            stats[f"excess_var_{label.lower()}"] = float("nan")
            continue

        f_arr = use_df[flux_col].to_numpy(dtype=float)
        e_arr = use_df[err_col].to_numpy(dtype=float)
        f_mean = float(np.mean(f_arr))
        f_std = float(np.std(f_arr, ddof=1)) if len(f_arr) >= 2 else 0.0
        frac_var = float(f_std / f_mean) if f_mean > 0 else float("nan")
        excess_var2 = max(f_std**2 - float(np.mean(e_arr**2)), 0.0)
        excess_frac = float(np.sqrt(excess_var2) / f_mean) if f_mean > 0 else float("nan")
        stats[f"frac_var_{label.lower()}"] = frac_var
        stats[f"excess_var_{label.lower()}"] = excess_frac
        stats[f"mean_flux_{label.lower()}"] = f_mean

        rows.append(
            pd.DataFrame(
                {
                    "mjd": use_df["epoch"].to_numpy(dtype=float) + GAIA_EPOCH_ZERO_MJD,
                    "flux": f_arr,
                    "flux_err": e_arr,
                    "band": "G",
                    "component": label,
                }
            )
        )

    lc_df = (
        pd.concat(rows, ignore_index=True).sort_values("mjd").reset_index(drop=True)
        if rows
        else pd.DataFrame(columns=["mjd", "flux", "flux_err", "band", "component"])
    )

    fv_a = float(stats.get("frac_var_a", float("nan")))
    fv_b = float(stats.get("frac_var_b", float("nan")))
    if np.isfinite(fv_a) and np.isfinite(fv_b) and fv_a > 0 and fv_b > 0:
        minvar = float(min(fv_a, fv_b))
        dlogvar = float(abs(np.log10(fv_a) - np.log10(fv_b)))
    else:
        minvar = float("nan")
        dlogvar = float("nan")

    mjd_span = float(lc_df["mjd"].max() - lc_df["mjd"].min()) if len(lc_df) >= 2 else 0.0
    summary: dict[str, object] = {
        "lens_source_id": int(lens_source_id),
        "source_id_a": sid_a,
        "source_id_b": sid_b,
        "component_id_a": cid_a,
        "component_id_b": cid_b,
        "ab_to_id12_sign": id12_sign,
        "n_raw_a": int(stats.get("n_raw_a", 0)),
        "n_raw_b": int(stats.get("n_raw_b", 0)),
        "flux_source_a": str(stats.get("flux_source_a", "none")),
        "flux_source_b": str(stats.get("flux_source_b", "none")),
        "mean_g_flux_a": float(stats.get("mean_flux_a", float("nan"))),
        "mean_g_flux_b": float(stats.get("mean_flux_b", float("nan"))),
        "frac_var_a": fv_a,
        "frac_var_b": fv_b,
        "excess_frac_var_a": float(stats.get("excess_var_a", float("nan"))),
        "excess_frac_var_b": float(stats.get("excess_var_b", float("nan"))),
        "minvar": minvar,
        "dlogvar": dlogvar,
        "mjd_min": float(lc_df["mjd"].min()) if not lc_df.empty else float("nan"),
        "mjd_max": float(lc_df["mjd"].max()) if not lc_df.empty else float("nan"),
        "baseline_days": mjd_span,
        "status": "OK" if (int(stats.get("n_raw_a", 0)) >= 5 and int(stats.get("n_raw_b", 0)) >= 5) else "SPARSE",
    }
    return lc_df, summary


def compute_bprp_asinh(bp_flux: float, rp_flux: float) -> float:
    """Compute Gaia GravLens asinh BP/RP color (Eq. 3 of Galluccio et al., arXiv:2612.05683v1)."""
    if not (np.isfinite(bp_flux) and np.isfinite(rp_flux)):
        return float("nan")
    scale = -2.5 / np.log(10.0)
    return float(scale * (np.arcsinh(bp_flux / 2.0) - np.arcsinh(rp_flux / 2.0)))


def _filter_transit_split_components(grp: pd.DataFrame) -> pd.DataFrame:
    """Discard probable single-source transit splits (<300 mas and n_obs < 11, per arXiv:2612.05683v1)."""
    if len(grp) <= 1 or "n_obs" not in grp.columns:
        return grp
    ra = grp["ra"].to_numpy(dtype=float)
    dec = grp["dec"].to_numpy(dtype=float)
    n_obs = grp["n_obs"].fillna(999).to_numpy(dtype=float)
    cos_dec = float(np.cos(np.deg2rad(np.mean(dec))))
    dra = (ra[:, None] - ra[None, :]) * cos_dec * 3600.0
    ddec = (dec[:, None] - dec[None, :]) * 3600.0
    dists = np.hypot(dra, ddec)
    np.fill_diagonal(dists, np.inf)
    closest_arcsec = np.min(dists, axis=1)
    keep = (n_obs >= 11) | (closest_arcsec >= 0.30)
    return grp.loc[keep]


def build_multiplet_summary(
    components_df: pd.DataFrame,
    *,
    min_separation_arcsec: float = 0.25,
    max_separation_arcsec: float = 6.0,
    filter_transit_splits: bool = True,
    max_delta_bprp_asinh: float = 0.65,
    max_wasserstein_distance: float = 0.25,
    min_comp_n_obs: int | None = None,
    min_g_mag_a: float | None = None,
    max_delta_g_mag: float | None = None,
    min_observed_components: int = 2,
    max_pairwise_sep_arcsec: float | None = None,
    min_third_comp_n_obs: int | None = None,
) -> pd.DataFrame:
    """Collapse component-level GravLens rows into one geometry summary row per lens_source_id.

    Components are sorted brightest-first (lowest g_mag, breaking ties by highest g_flux) so
    Component A is the primary image and Component B is the brightest secondary image.
    Applies the arXiv:2612.05683v1 transit-split cut (n_obs >= 11 or closest_dist >= 0.30")
    and computes Gaia asinh BP/RP color consistency between components A and B.
    """
    if components_df.empty:
        return pd.DataFrame(
            columns=[
                "lens_source_id",
                "name",
                "flag",
                "n_components_observed",
                "n_components_catalog",
                "ra_center",
                "dec_center",
                "ra_a",
                "dec_a",
                "g_mag_a",
                "g_flux_a",
                "ra_b",
                "dec_b",
                "g_mag_b",
                "g_flux_b",
                "sep_ab_arcsec",
                "pa_ab_deg",
                "flux_ratio_ba",
                "delta_g_mag",
                "delta_bprp_asinh",
                "is_color_consistent",
                "hesiod_score_max",
                "any_is_quasar",
                "redshift_qsoc",
                "wasserstein_distance_min",
                "max_sep_arcsec",
            ]
        )

    records: list[dict] = []
    for lens_id, grp in components_df.groupby("lens_source_id", sort=False):
        clean_grp = _filter_transit_split_components(grp) if filter_transit_splits else grp
        if len(clean_grp) < max(2, int(min_observed_components)):
            continue
        ordered = clean_grp.sort_values(
            by=["g_mag", "g_flux"], ascending=[True, False], na_position="last"
        ).reset_index(drop=True)
        comp_a = ordered.iloc[0]
        comp_b = ordered.iloc[1]

        ra_a = float(comp_a["ra"])
        dec_a = float(comp_a["dec"])
        ra_b = float(comp_b["ra"])
        dec_b = float(comp_b["dec"])

        cos_dec = np.cos(np.deg2rad(dec_a))
        dra_ab_arcsec = (ra_b - ra_a) * cos_dec * 3600.0
        ddec_ab_arcsec = (dec_b - dec_a) * 3600.0
        sep_ab = float(np.hypot(dra_ab_arcsec, ddec_ab_arcsec))
        pa_ab = float(np.rad2deg(np.arctan2(dra_ab_arcsec, ddec_ab_arcsec)) % 360.0)

        ra_vec = ordered["ra"].to_numpy(dtype=float)
        dec_vec = ordered["dec"].to_numpy(dtype=float)
        dra_all = (ra_vec - ra_a) * cos_dec * 3600.0
        ddec_all = (dec_vec - dec_a) * 3600.0
        max_sep = float(np.max(np.hypot(dra_all, ddec_all)))
        pairwise_dra = (ra_vec[:, None] - ra_vec[None, :]) * cos_dec * 3600.0
        pairwise_ddec = (dec_vec[:, None] - dec_vec[None, :]) * 3600.0
        pairwise_max_sep = float(np.max(np.hypot(pairwise_dra, pairwise_ddec)))

        if not (min_separation_arcsec <= sep_ab <= max_separation_arcsec):
            continue
        if max_pairwise_sep_arcsec is not None and pairwise_max_sep > max_pairwise_sep_arcsec:
            continue
        if min_third_comp_n_obs is not None and len(ordered) >= 3:
            n_obs_c_val = float(ordered.iloc[2].get("n_obs", 0)) if pd.notna(ordered.iloc[2].get("n_obs")) else 0.0
            if n_obs_c_val < min_third_comp_n_obs:
                continue

        if min_comp_n_obs is not None:
            n_obs_a = float(comp_a.get("n_obs", 0)) if pd.notna(comp_a.get("n_obs")) else 0.0
            n_obs_b = float(comp_b.get("n_obs", 0)) if pd.notna(comp_b.get("n_obs")) else 0.0
            if n_obs_a < min_comp_n_obs or n_obs_b < min_comp_n_obs:
                continue

        g_flux_a = float(comp_a["g_flux"]) if pd.notna(comp_a.get("g_flux")) else np.nan
        g_flux_b = float(comp_b["g_flux"]) if pd.notna(comp_b.get("g_flux")) else np.nan
        g_mag_a = float(comp_a["g_mag"]) if pd.notna(comp_a.get("g_mag")) else np.nan
        g_mag_b = float(comp_b["g_mag"]) if pd.notna(comp_b.get("g_mag")) else np.nan

        if min_g_mag_a is not None and np.isfinite(g_mag_a) and g_mag_a < min_g_mag_a:
            continue
        if (
            max_delta_g_mag is not None
            and np.isfinite(g_mag_a)
            and np.isfinite(g_mag_b)
            and abs(g_mag_b - g_mag_a) > max_delta_g_mag
        ):
            continue

        if np.isfinite(g_flux_a) and g_flux_a > 0 and np.isfinite(g_flux_b):
            flux_ratio = float(g_flux_b / g_flux_a)
        elif np.isfinite(g_mag_a) and np.isfinite(g_mag_b):
            flux_ratio = float(10.0 ** (-0.4 * (g_mag_b - g_mag_a)))
        else:
            flux_ratio = np.nan

        bprp_a = compute_bprp_asinh(
            float(comp_a["bp_flux"]) if pd.notna(comp_a.get("bp_flux")) else np.nan,
            float(comp_a["rp_flux"]) if pd.notna(comp_a.get("rp_flux")) else np.nan,
        )
        bprp_b = compute_bprp_asinh(
            float(comp_b["bp_flux"]) if pd.notna(comp_b.get("bp_flux")) else np.nan,
            float(comp_b["rp_flux"]) if pd.notna(comp_b.get("rp_flux")) else np.nan,
        )
        delta_bprp = abs(bprp_a - bprp_b) if (np.isfinite(bprp_a) and np.isfinite(bprp_b)) else np.nan

        weights = ordered["g_flux"].to_numpy(dtype=float)
        if np.all(np.isfinite(weights)) and np.sum(weights) > 0:
            ra_center = float(np.average(ordered["ra"].to_numpy(dtype=float), weights=weights))
            dec_center = float(np.average(ordered["dec"].to_numpy(dtype=float), weights=weights))
        else:
            ra_center = float(ordered["ra"].mean())
            dec_center = float(ordered["dec"].mean())

        hesiod_vals = ordered["hesiod_score_mean"].dropna() if "hesiod_score_mean" in ordered else pd.Series(dtype=float)
        redshift_vals = ordered["redshift_qsoc"].dropna() if "redshift_qsoc" in ordered else pd.Series(dtype=float)
        wass_vals = (
            ordered["wasserstein_distance_min"].dropna()
            if "wasserstein_distance_min" in ordered
            else pd.Series(dtype=float)
        )
        wass_min = float(wass_vals.min()) if not wass_vals.empty else np.nan
        is_qso_series = (
            ordered["is_quasar"].fillna(False) if "is_quasar" in ordered else pd.Series([False])
        )

        # Color-consistent: when both components have BP/RP fluxes, require matching asinh colors;
        # when BP/RP is blended/missing in Gaia, allow small Wasserstein distance or close blends (<2").
        if np.isfinite(delta_bprp):
            is_color_ok = bool(delta_bprp <= max_delta_bprp_asinh)
        else:
            is_color_ok = bool(
                (np.isfinite(wass_min) and wass_min <= max_wasserstein_distance)
                or (sep_ab < 2.0)
            )

        n_obs_clean = int(len(ordered))
        if n_obs_clean >= 4:
            quad_morph = "QUAD_4PLUS"
        elif n_obs_clean == 3:
            quad_morph = "CUSP_FOLD_TRIPLE" if sep_ab < 0.65 * pairwise_max_sep else "SYM_TRIPLE"
        else:
            quad_morph = "DOUBLE"

        comp_c = ordered.iloc[2] if n_obs_clean >= 3 else None
        comp_d = ordered.iloc[3] if n_obs_clean >= 4 else None

        records.append(
            {
                "lens_source_id": int(lens_id),
                "name": str(comp_a.get("name", "") or ""),
                "flag": int(comp_a.get("flag", 0)) if pd.notna(comp_a.get("flag")) else 0,
                "n_components_observed": n_obs_clean,
                "n_components_catalog": int(comp_a.get("n_components", n_obs_clean)),
                "quad_morphology": quad_morph,
                "ra_center": ra_center,
                "dec_center": dec_center,
                "ra_a": ra_a,
                "dec_a": dec_a,
                "g_mag_a": g_mag_a,
                "g_flux_a": g_flux_a,
                "ra_b": ra_b,
                "dec_b": dec_b,
                "g_mag_b": g_mag_b,
                "g_flux_b": g_flux_b,
                "ra_c": float(comp_c["ra"]) if comp_c is not None else np.nan,
                "dec_c": float(comp_c["dec"]) if comp_c is not None else np.nan,
                "g_mag_c": float(comp_c["g_mag"]) if (comp_c is not None and pd.notna(comp_c.get("g_mag"))) else np.nan,
                "ra_d": float(comp_d["ra"]) if comp_d is not None else np.nan,
                "dec_d": float(comp_d["dec"]) if comp_d is not None else np.nan,
                "g_mag_d": float(comp_d["g_mag"]) if (comp_d is not None and pd.notna(comp_d.get("g_mag"))) else np.nan,
                "sep_ab_arcsec": sep_ab,
                "pa_ab_deg": pa_ab,
                "flux_ratio_ba": flux_ratio,
                "delta_g_mag": float(g_mag_b - g_mag_a)
                if np.isfinite(g_mag_a) and np.isfinite(g_mag_b)
                else np.nan,
                "delta_bprp_asinh": float(delta_bprp) if np.isfinite(delta_bprp) else np.nan,
                "is_color_consistent": is_color_ok,
                "hesiod_score_max": float(hesiod_vals.max()) if not hesiod_vals.empty else np.nan,
                "any_is_quasar": bool(is_qso_series.any()),
                "redshift_qsoc": float(redshift_vals.iloc[0]) if not redshift_vals.empty else np.nan,
                "wasserstein_distance_min": wass_min,
                "max_sep_arcsec": max_sep,
                "pairwise_max_sep_arcsec": pairwise_max_sep,
            }
        )

    out_df = pd.DataFrame(records)
    if not out_df.empty:
        out_df = out_df.sort_values(
            by=["hesiod_score_max", "flag", "g_mag_a"],
            ascending=[False, False, True],
            na_position="last",
        ).reset_index(drop=True)
    return out_df


def build_single_quasar_summary(components_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize isolated n_components = 1 Gaia DR4 quasars into the match-rubin target schema."""
    if components_df.empty:
        return pd.DataFrame(
            columns=[
                "lens_source_id",
                "name",
                "flag",
                "n_components_observed",
                "n_components_catalog",
                "ra_center",
                "dec_center",
                "ra_a",
                "dec_a",
                "g_mag_a",
                "g_flux_a",
                "ra_b",
                "dec_b",
                "g_mag_b",
                "g_flux_b",
                "sep_ab_arcsec",
                "pa_ab_deg",
                "flux_ratio_ba",
                "delta_g_mag",
                "delta_bprp_asinh",
                "is_color_consistent",
                "hesiod_score_max",
                "any_is_quasar",
                "redshift_qsoc",
                "wasserstein_distance_min",
                "max_sep_arcsec",
            ]
        )

    dedup = components_df.drop_duplicates(subset=["lens_source_id"]).copy()
    records: list[dict] = []
    for row in dedup.itertuples(index=False):
        ra_a = float(row.ra)
        dec_a = float(row.dec)
        g_mag_a = float(row.g_mag) if pd.notna(getattr(row, "g_mag", np.nan)) else np.nan
        g_flux_a = float(row.g_flux) if pd.notna(getattr(row, "g_flux", np.nan)) else np.nan
        hesiod = float(row.hesiod_score_mean) if pd.notna(getattr(row, "hesiod_score_mean", np.nan)) else np.nan
        z_qsoc = float(row.redshift_qsoc) if pd.notna(getattr(row, "redshift_qsoc", np.nan)) else np.nan
        records.append(
            {
                "lens_source_id": int(row.lens_source_id),
                "name": str(getattr(row, "name", "") or ""),
                "flag": int(row.flag) if pd.notna(getattr(row, "flag", np.nan)) else 0,
                "n_components_observed": 1,
                "n_components_catalog": 1,
                "ra_center": ra_a,
                "dec_center": dec_a,
                "ra_a": ra_a,
                "dec_a": dec_a,
                "g_mag_a": g_mag_a,
                "g_flux_a": g_flux_a,
                "ra_b": np.nan,
                "dec_b": np.nan,
                "g_mag_b": np.nan,
                "g_flux_b": np.nan,
                "sep_ab_arcsec": 0.0,
                "pa_ab_deg": np.nan,
                "flux_ratio_ba": 0.5,
                "delta_g_mag": np.nan,
                "delta_bprp_asinh": np.nan,
                "is_color_consistent": True,
                "hesiod_score_max": hesiod,
                "any_is_quasar": True,
                "redshift_qsoc": z_qsoc,
                "wasserstein_distance_min": np.nan,
                "max_sep_arcsec": 0.0,
            }
        )
    out_df = pd.DataFrame(records)
    if not out_df.empty:
        out_df = out_df.sort_values(
            by=["hesiod_score_max", "g_mag_a"], ascending=[False, True], na_position="last"
        ).reset_index(drop=True)
    return out_df


def _chunked(values: list, size: int = 300) -> list[list]:
    return [values[i : i + size] for i in range(0, len(values), size)]


def _galactic_lat_deg(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Compute exact IAU/ICRS Galactic latitude b (deg) without heavy Astropy SkyCoord overhead."""
    ra_r = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec_r = np.deg2rad(np.asarray(dec_deg, dtype=float))
    # North Galactic Pole (J2000 ICRS): alpha_NGP = 192.85948°, delta_NGP = +27.12825°
    a_ngp = np.deg2rad(192.85948)
    d_ngp = np.deg2rad(27.12825)
    sin_b = np.sin(d_ngp) * np.sin(dec_r) + np.cos(d_ngp) * np.cos(dec_r) * np.cos(ra_r - a_ngp)
    return np.rad2deg(np.arcsin(np.clip(sin_b, -1.0, 1.0)))


def _filter_extragalactic_south(df: pd.DataFrame, *, min_abs_b_deg: float = 18.0) -> pd.DataFrame:
    """Keep extragalactic |b| >= min_abs_b_deg rows and mask LMC/SMC cores locally in <2 ms."""
    if df.empty or not {"ra", "dec"} <= set(df.columns):
        return df
    ra = df["ra"].to_numpy(dtype=float)
    dec = df["dec"].to_numpy(dtype=float)
    b_deg = _galactic_lat_deg(ra, dec)
    in_lmc = (ra >= 70.0) & (ra <= 92.0) & (dec >= -73.5) & (dec <= -64.0)
    in_smc = (ra >= 7.0) & (ra <= 21.0) & (dec >= -75.5) & (dec <= -70.0)
    mask = (np.abs(b_deg) >= min_abs_b_deg) & (~in_lmc) & (~in_smc)
    return df.loc[mask].reset_index(drop=True)


def build_gdr3_astrometry_boxes_adql(
    centers: list[tuple[float, float]],
    *,
    half_box_arcsec: float = 5.5,
) -> str:
    """Build Q3C/pgSphere 2D spatial index ADQL query on gaiadr3.gaia_source for parallax/PM vetting."""
    if not centers:
        raise ValueError("centers must be non-empty.")
    rad_deg = max(half_box_arcsec / 3600.0, 0.0005)
    circles = [
        f"1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.6f}, {dec0:.6f}, {rad_deg:.6f}))"
        for ra0, dec0 in centers
    ]
    where_sql = " OR ".join(circles)
    return (
        "SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, parallax_error, "
        "pmra, pmra_error, pmdec, pmdec_error, ruwe, "
        "classprob_dsc_combmod_quasar, classprob_dsc_combmod_star "
        f"FROM gaiadr3.gaia_source WHERE {where_sql}"
    )


def evaluate_zero_pm_gate(
    multiplets_df: pd.DataFrame,
    components_df: pd.DataFrame,
    gdr3_df: pd.DataFrame,
    *,
    match_radius_arcsec: float = 0.85,
    max_parallax_snr: float = 3.5,
) -> pd.DataFrame:
    """Attach Gaia DR3 proper-motion / parallax / star-probability diagnostics and extragalactic gate."""
    if multiplets_df.empty:
        return multiplets_df.copy()

    out = multiplets_df.copy()
    has_gdr3 = not gdr3_df.empty and {"ra", "dec"} <= set(gdr3_df.columns)
    g_ra = gdr3_df["ra"].to_numpy(dtype=float) if has_gdr3 else np.array([], dtype=float)
    g_dec = gdr3_df["dec"].to_numpy(dtype=float) if has_gdr3 else np.array([], dtype=float)

    n_matched_list: list[int] = []
    max_plx_list: list[float] = []
    max_pm_snr_list: list[float] = []
    max_pm_mas_list: list[float] = []
    max_pstar_list: list[float] = []
    pass_list: list[bool] = []
    reason_list: list[str] = []

    for row in out.itertuples(index=False):
        lid = int(row.lens_source_id)
        sub_c = components_df[components_df["lens_source_id"] == lid]
        if "component_flag" in sub_c.columns:
            sub_c = sub_c[sub_c["component_flag"].fillna(0) == 0]
        if sub_c.empty or not has_gdr3:
            n_matched_list.append(0)
            max_plx_list.append(0.0)
            max_pm_snr_list.append(0.0)
            max_pm_mas_list.append(0.0)
            max_pstar_list.append(0.0)
            pass_list.append(True)
            reason_list.append("OK_NO_GDR3")
            continue

        c_ra = sub_c["ra"].to_numpy(dtype=float)
        c_dec = sub_c["dec"].to_numpy(dtype=float)
        cos_d = max(float(np.cos(np.deg2rad(float(np.mean(c_dec))))), 0.1)

        matched_idx: set[int] = set()
        for ra_i, dec_i in zip(c_ra, c_dec, strict=True):
            sep = np.hypot((g_ra - ra_i) * cos_d * 3600.0, (g_dec - dec_i) * 3600.0)
            for idx in np.where(sep <= match_radius_arcsec)[0]:
                matched_idx.add(int(idx))

        if not matched_idx:
            n_matched_list.append(0)
            max_plx_list.append(0.0)
            max_pm_snr_list.append(0.0)
            max_pm_mas_list.append(0.0)
            max_pstar_list.append(0.0)
            pass_list.append(True)
            reason_list.append("OK_UNMATCHED_FAINT")
            continue

        gsub = gdr3_df.iloc[sorted(matched_idx)]
        max_plx_snr = 0.0
        max_pm_snr = 0.0
        max_pm_mas = 0.0
        max_pstar = 0.0
        veto_reasons: list[str] = []

        for gr in gsub.itertuples(index=False):
            plx = float(getattr(gr, "parallax", np.nan))
            plx_err = float(getattr(gr, "parallax_error", np.nan))
            plx_snr = (plx / plx_err) if (np.isfinite(plx) and np.isfinite(plx_err) and plx_err > 0 and plx > 0) else 0.0

            pmra = float(getattr(gr, "pmra", np.nan))
            pmra_err = float(getattr(gr, "pmra_error", np.nan))
            pmdec = float(getattr(gr, "pmdec", np.nan))
            pmdec_err = float(getattr(gr, "pmdec_error", np.nan))
            if np.isfinite(pmra) and np.isfinite(pmdec):
                pm_mas = float(np.hypot(pmra, pmdec))
            else:
                pm_mas = 0.0
            if np.isfinite(pmra) and np.isfinite(pmdec) and np.isfinite(pmra_err) and np.isfinite(pmdec_err) and pmra_err > 0 and pmdec_err > 0:
                pm_snr = float(np.hypot(pmra / pmra_err, pmdec / pmdec_err))
            else:
                pm_snr = 0.0

            ruwe_val = float(getattr(gr, "ruwe", np.nan))
            ruwe = ruwe_val if np.isfinite(ruwe_val) else 1.0
            pstar_val = float(getattr(gr, "classprob_dsc_combmod_star", np.nan))
            pstar = pstar_val if np.isfinite(pstar_val) else 0.0

            max_plx_snr = max(max_plx_snr, plx_snr)
            max_pm_snr = max(max_pm_snr, pm_snr)
            max_pm_mas = max(max_pm_mas, pm_mas)
            max_pstar = max(max_pstar, pstar)

            if plx_snr >= max_parallax_snr:
                veto_reasons.append("STAR_PARALLAX")
            elif pm_mas >= 15.0 and pm_snr >= 8.0:
                veto_reasons.append("HIGH_PM_STAR")
            elif pm_mas >= 5.0 and pm_snr >= 5.0 and (ruwe < 1.5 or pstar >= 0.90):
                veto_reasons.append("STAR_PROPER_MOTION")

        n_matched_list.append(len(matched_idx))
        max_plx_list.append(round(max_plx_snr, 3))
        max_pm_snr_list.append(round(max_pm_snr, 3))
        max_pm_mas_list.append(round(max_pm_mas, 3))
        max_pstar_list.append(round(max_pstar, 4))
        is_ok = len(veto_reasons) == 0
        pass_list.append(is_ok)
        reason_list.append("OK_ZERO_PM" if is_ok else veto_reasons[0])

    out["n_gdr3_matched"] = n_matched_list
    out["max_plx_snr"] = max_plx_list
    out["max_pm_snr"] = max_pm_snr_list
    out["max_pm_masyr"] = max_pm_mas_list
    out["max_p_star"] = max_pstar_list
    out["passes_zero_pm_gate"] = pass_list
    out["astrometry_veto_reason"] = reason_list
    return out


class GaiaGravLensClient:
    """Synchronous TAP client for ESA Gaia DR4 GravLens tables."""

    def __init__(self, cfg: GaiaConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=cfg.timeout_seconds,
            headers={"User-Agent": "gravlens-rubin-td/0.1.0"},
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> GaiaGravLensClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def run_adql(self, query: str, *, max_retries: int = 3) -> pd.DataFrame:
        """Execute a synchronous ADQL query against ESA Gaia TAP with transient retry handling."""
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = self._client.post(
                    self.cfg.tap_sync_url,
                    data={
                        "REQUEST": "doQuery",
                        "LANG": "ADQL",
                        "FORMAT": "csv",
                        "QUERY": query,
                    },
                )
                if response.status_code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                response.raise_for_status()
                text = response.text.strip()
                if not text:
                    return pd.DataFrame()
                return pd.read_csv(io.StringIO(text))
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"ESA Gaia TAP query failed after {max_retries} attempts.")

    def _enrich_components(
        self,
        seed_df: pd.DataFrame,
        *,
        expand_siblings: bool = True,
        fetch_redshifts: bool = True,
        fetch_combinations: bool = True,
    ) -> pd.DataFrame:
        """Expand all sibling components and attach GravLens redshift & spectral similarity."""
        if seed_df.empty:
            return seed_df

        lens_ids = sorted(seed_df["lens_source_id"].dropna().astype(int).unique().tolist())
        if expand_siblings:
            frames = [
                self.run_adql(build_gravlens_by_lens_ids_adql(chunk))
                for chunk in _chunked(lens_ids, 450)
            ]
            components_df = pd.concat(frames, ignore_index=True).drop_duplicates(
                subset=["lens_source_id", "source_id"]
            )
        else:
            components_df = seed_df.copy()

        if fetch_redshifts and not components_df.empty and "matched_source_id" in components_df.columns:
            # Per arXiv:2612.05683v1 Appendix B.2, grav_lens_redshift joins on matched_source_id
            matched_ids = sorted(
                components_df["matched_source_id"].dropna().astype("int64").unique().tolist()
            )
            z_frames: list[pd.DataFrame] = []
            for chunk in _chunked(matched_ids, 450):
                try:
                    z_frames.append(self.run_adql(build_gravlens_redshifts_adql(chunk)))
                except Exception:
                    continue
            z_df = pd.concat(z_frames, ignore_index=True) if z_frames else pd.DataFrame()
            if not z_df.empty:
                z_df = z_df.drop_duplicates(subset=["source_id"]).rename(
                    columns={"source_id": "matched_source_id"}
                )
                components_df = components_df.merge(z_df, on="matched_source_id", how="left")

        if fetch_combinations and not components_df.empty:
            comb_frames: list[pd.DataFrame] = []
            for chunk in _chunked(lens_ids, 150):
                try:
                    comb_frames.append(self.run_adql(build_gravlens_combination_adql(chunk)))
                except Exception:
                    continue
            comb_df = pd.concat(comb_frames, ignore_index=True) if comb_frames else pd.DataFrame()
            if not comb_df.empty and "wasserstein_distance" in comb_df.columns:
                wass = (
                    comb_df.groupby("lens_source_id", as_index=False)["wasserstein_distance"]
                    .min()
                    .rename(columns={"wasserstein_distance": "wasserstein_distance_min"})
                )
                components_df = components_df.merge(wass, on="lens_source_id", how="left")

        return components_df

    def fetch_candidates(
        self,
        *,
        limit: int | None = None,
        fields: list[SkyField] | tuple[SkyField, ...] | None = None,
        min_hesiod_score: float | None = None,
        quasars_only: bool = False,
        expand_siblings: bool = True,
        min_separation_arcsec: float | None = None,
        max_separation_arcsec: float | None = None,
        min_comp_n_obs: int | None = None,
        min_g_mag_a: float | None = None,
        max_delta_g_mag: float | None = None,
        components_out: Path | None = None,
        multiplets_out: Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch GravLens components, enrich with siblings/redshifts/spectra, and summarize."""
        query = build_gravlens_adql(
            self.cfg,
            limit=limit,
            fields=fields,
            min_hesiod_score=min_hesiod_score,
            quasars_only=quasars_only,
        )
        seed_df = self.run_adql(query)
        components_df = self._enrich_components(
            seed_df,
            expand_siblings=expand_siblings,
            fetch_redshifts=True,
            fetch_combinations=True,
        )
        multiplets_df = build_multiplet_summary(
            components_df,
            min_separation_arcsec=(
                min_separation_arcsec if min_separation_arcsec is not None else self.cfg.min_separation_arcsec
            ),
            max_separation_arcsec=(
                max_separation_arcsec if max_separation_arcsec is not None else self.cfg.max_separation_arcsec
            ),
            min_comp_n_obs=min_comp_n_obs,
            min_g_mag_a=min_g_mag_a,
            max_delta_g_mag=max_delta_g_mag,
        )

        if components_out is not None:
            components_out.parent.mkdir(parents=True, exist_ok=True)
            components_df.to_parquet(components_out, index=False)
        if multiplets_out is not None:
            multiplets_out.parent.mkdir(parents=True, exist_ok=True)
            multiplets_df.to_parquet(multiplets_out, index=False)

        return components_df, multiplets_df

    def fetch_single_quasar_controls(
        self,
        *,
        limit: int = 100,
        fields: list[SkyField] | tuple[SkyField, ...] | None = RUBIN_DDF_FIELDS,
        min_hesiod_score: float | None = None,
        g_mag_min: float = 18.0,
        g_mag_max: float = 21.2,
        min_n_obs: int = 11,
        components_out: Path | None = None,
        controls_out: Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch isolated n_components = 1 Gaia DR4 quasars for empirical FPR calibration."""
        query = build_single_quasar_control_adql(
            self.cfg,
            limit=limit,
            fields=fields,
            min_hesiod_score=min_hesiod_score,
            g_mag_min=g_mag_min,
            g_mag_max=g_mag_max,
            min_n_obs=min_n_obs,
        )
        seed_df = self.run_adql(query)
        components_df = self._enrich_components(
            seed_df,
            expand_siblings=False,
            fetch_redshifts=True,
            fetch_combinations=False,
        )
        controls_df = build_single_quasar_summary(components_df)

        if components_out is not None:
            components_out.parent.mkdir(parents=True, exist_ok=True)
            components_df.to_parquet(components_out, index=False)
        if controls_out is not None:
            controls_out.parent.mkdir(parents=True, exist_ok=True)
            controls_df.to_parquet(controls_out, index=False)

        return components_df, controls_df

    def fetch_by_source_ids(
        self,
        source_ids: list[int],
        *,
        components_out: Path | None = None,
        multiplets_out: Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch full GravLens multiplet records for a known list of GravLens component source_ids."""
        seed_frames = [
            self.run_adql(build_gravlens_by_source_ids_adql(chunk))
            for chunk in _chunked(source_ids, 150)
        ]
        seed_df = pd.concat(seed_frames, ignore_index=True) if seed_frames else pd.DataFrame()
        components_df = self._enrich_components(
            seed_df,
            expand_siblings=True,
            fetch_redshifts=True,
            fetch_combinations=True,
        )
        multiplets_df = build_multiplet_summary(
            components_df,
            min_separation_arcsec=0.1,
            max_separation_arcsec=10.0,
            filter_transit_splits=True,
        )
        if components_out is not None:
            components_out.parent.mkdir(parents=True, exist_ok=True)
            components_df.to_parquet(components_out, index=False)
        if multiplets_out is not None:
            multiplets_out.parent.mkdir(parents=True, exist_ok=True)
            multiplets_df.to_parquet(multiplets_out, index=False)
        return components_df, multiplets_df

    def fetch_observations(self, lens_source_id: int) -> pd.DataFrame:
        """Fetch transit-level Gaia DR4 epoch observations for one GravLens multiplet."""
        df = self.run_adql(build_gravlens_observations_adql(lens_source_id))
        if not df.empty and {"component_id", "epoch"} <= set(df.columns):
            df = df.sort_values(["component_id", "epoch"]).reset_index(drop=True)
        return df

    def fetch_observations_batch(
        self,
        lens_source_ids: list[int],
        *,
        chunk_size: int = 25,
        out_path: Path | None = None,
    ) -> pd.DataFrame:
        """Fetch transit-level Gaia DR4 epoch observations for multiple GravLens systems."""
        unique_ids = sorted({int(x) for x in lens_source_ids})
        frames: list[pd.DataFrame] = []
        for chunk in _chunked(unique_ids, chunk_size):
            df_chunk = self.run_adql(build_gravlens_observations_batch_adql(chunk))
            if not df_chunk.empty:
                frames.append(df_chunk)
        out_df = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates(subset=["lens_source_id", "source_id", "observation_id"])
            .sort_values(["lens_source_id", "component_id", "epoch"])
            .reset_index(drop=True)
            if frames
            else pd.DataFrame(columns=GRAVLENS_OBSERVATION_COLUMNS)
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_parquet(out_path, index=False)
        return out_df

    def fetch_gdr3_astrometry_for_multiplets(
        self,
        multiplets_df: pd.DataFrame,
        components_df: pd.DataFrame | None = None,
        *,
        chunk_size: int = 12,
        half_box_arcsec: float = 5.5,
    ) -> pd.DataFrame:
        """Batch-fetch Gaia DR3 proper motion, parallax, RUWE, and star probabilities around multiplets.

        Uses fast primary-key `source_id IN (...)` lookups via `matched_source_id` when `components_df`
        is provided, falling back to Q3C `CONTAINS(POINT, CIRCLE)` only for components lacking a GDR3 ID.
        """
        if multiplets_df.empty:
            return pd.DataFrame()

        frames: list[pd.DataFrame] = []
        need_q3c_lids: set[int] = set(multiplets_df["lens_source_id"].astype(int).tolist())

        if components_df is not None and not components_df.empty and "matched_source_id" in components_df.columns:
            keep_lids = need_q3c_lids
            sub_c = components_df[components_df["lens_source_id"].isin(keep_lids)].copy()
            valid_msid = sub_c["matched_source_id"].dropna()
            gdr3_ids = sorted({int(v) for v in valid_msid.to_numpy(dtype=np.float64) if v > 0})
            for id_chunk in _chunked(gdr3_ids, 350):
                id_sql = ", ".join(str(sid) for sid in id_chunk)
                adql_pk = (
                    "SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, parallax_error, "
                    "pmra, pmra_error, pmdec, pmdec_error, ruwe, "
                    "classprob_dsc_combmod_quasar, classprob_dsc_combmod_star "
                    f"FROM gaiadr3.gaia_source WHERE source_id IN ({id_sql})"
                )
                df_pk = self.run_adql(adql_pk)
                if not df_pk.empty:
                    frames.append(df_pk)

            # Only run Q3C circle search for systems with any unmatched component (matched_source_id is NaN)
            fully_matched_lids: set[int] = set()
            for lid, grp in sub_c.groupby("lens_source_id"):
                if grp["matched_source_id"].notna().all():
                    fully_matched_lids.add(int(lid))
            need_q3c_lids = keep_lids - fully_matched_lids

        if need_q3c_lids:
            q3c_mult = multiplets_df[multiplets_df["lens_source_id"].isin(need_q3c_lids)]
            centers = [(float(r.ra_center), float(r.dec_center)) for r in q3c_mult.itertuples(index=False)]
            chunks = _chunked(centers, chunk_size)

            def _query_chunk(ch: list[tuple[float, float]]) -> pd.DataFrame:
                with GaiaGravLensClient(self.cfg) as sub_client:
                    return sub_client.run_adql(
                        build_gdr3_astrometry_boxes_adql(ch, half_box_arcsec=half_box_arcsec)
                    )

            with ThreadPoolExecutor(max_workers=2) as pool:
                for df_c in pool.map(_query_chunk, chunks):
                    if not df_c.empty:
                        frames.append(df_c)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["source_id"]).reset_index(drop=True)

    def fetch_quad_candidates(
        self,
        *,
        limit_per_sector: int = 350,
        min_components: int = 3,
        max_components: int = 6,
        max_pairwise_sep_arcsec: float = 4.5,
        min_hesiod_score: float | None = None,
        min_third_comp_n_obs: int = 4,
        min_g_mag_a: float = 16.5,
        rubin_footprint_only: bool = True,
        include_unscored: bool = False,
        filter_zero_pm: bool = False,
        components_out: Path | None = None,
        multiplets_out: Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch Southern extragalactic 3- to 6-image compact GravLens quad/triple candidates."""
        seed_frames: list[pd.DataFrame] = []
        if rubin_footprint_only:
            all_fields = [*RUBIN_EXPANDED_SOUTH_FIELDS, *RUBIN_WIDE_WFD_SOUTH_FIELDS]
            for field_group in (all_fields[:7], all_fields[7:]):
                box_sql = _fields_where_clause(field_group)[1:-1]
                q_box = build_quad_gravlens_adql(
                    sector_where=box_sql,
                    limit=max(limit_per_sector * 3, 900),
                    min_components=min_components,
                    max_components=max_components,
                    g_mag_min=min_g_mag_a,
                    g_mag_max=self.cfg.g_mag_max,
                    min_n_obs=self.cfg.min_n_obs,
                    hesiod_mode="scored" if min_hesiod_score is not None else "any",
                    min_hesiod_score=min_hesiod_score or 0.0,
                )
                dfb = self.run_adql(q_box)
                if not dfb.empty:
                    seed_frames.append(dfb)
        else:
            # Fast all-South B-tree-indexed TAP sweeps (5s each), then exact local |b|>=18° + LMC/SMC mask!
            south_sql = "c.dec <= 5.0"
            cap_limit = max(limit_per_sector * 10, 3500)
            q_scored = build_quad_gravlens_adql(
                sector_where=south_sql,
                limit=cap_limit,
                min_components=min_components,
                max_components=max_components,
                g_mag_min=min_g_mag_a,
                g_mag_max=self.cfg.g_mag_max,
                min_n_obs=max(12, self.cfg.min_n_obs),
                hesiod_mode="scored",
                min_hesiod_score=min_hesiod_score if min_hesiod_score is not None else 0.30,
            )
            df1 = _filter_extragalactic_south(self.run_adql(q_scored))
            if not df1.empty:
                seed_frames.append(df1)

            q_four = build_quad_gravlens_adql(
                sector_where=south_sql,
                limit=cap_limit,
                min_components=max(4, min_components),
                max_components=max_components,
                g_mag_min=min_g_mag_a,
                g_mag_max=21.2,
                min_n_obs=15,
                hesiod_mode="any",
            )
            df2 = _filter_extragalactic_south(self.run_adql(q_four))
            if not df2.empty:
                seed_frames.append(df2)

            if include_unscored:
                q_unscored = build_quad_gravlens_adql(
                    sector_where=south_sql,
                    limit=cap_limit,
                    min_components=min_components,
                    max_components=max_components,
                    g_mag_min=min_g_mag_a,
                    g_mag_max=self.cfg.g_mag_max,
                    min_n_obs=25,
                    hesiod_mode="any",
                )
                dfa = _filter_extragalactic_south(self.run_adql(q_unscored))
                if not dfa.empty:
                    seed_frames.append(dfa)

        seed_df = (
            pd.concat(seed_frames, ignore_index=True).drop_duplicates(subset=["lens_source_id", "source_id"])
            if seed_frames
            else pd.DataFrame()
        )
        # Stage 1: expand sibling components only, then discard >max_pairwise_sep_arcsec wide junk before TAP joins!
        raw_components_df = self._enrich_components(
            seed_df,
            expand_siblings=True,
            fetch_redshifts=False,
            fetch_combinations=False,
        )
        prelim_multiplets = build_multiplet_summary(
            raw_components_df,
            min_separation_arcsec=0.20,
            max_separation_arcsec=max_pairwise_sep_arcsec,
            filter_transit_splits=True,
            min_observed_components=min_components,
            max_pairwise_sep_arcsec=max_pairwise_sep_arcsec,
            min_third_comp_n_obs=min_third_comp_n_obs,
            min_g_mag_a=min_g_mag_a,
        )
        compact_ids = set(prelim_multiplets["lens_source_id"]) if not prelim_multiplets.empty else set()
        compact_comp_seed = (
            raw_components_df[raw_components_df["lens_source_id"].isin(compact_ids)].copy()
            if compact_ids
            else pd.DataFrame()
        )
        # Stage 2: enrich redshifts + spectral combinations ONLY on the compact survivors
        components_df = self._enrich_components(
            compact_comp_seed,
            expand_siblings=False,
            fetch_redshifts=True,
            fetch_combinations=True,
        )
        multiplets_df = build_multiplet_summary(
            components_df,
            min_separation_arcsec=0.20,
            max_separation_arcsec=max_pairwise_sep_arcsec,
            filter_transit_splits=True,
            min_observed_components=min_components,
            max_pairwise_sep_arcsec=max_pairwise_sep_arcsec,
            min_third_comp_n_obs=min_third_comp_n_obs,
            min_g_mag_a=min_g_mag_a,
        )
        if not multiplets_df.empty and filter_zero_pm:
            gdr3_df = self.fetch_gdr3_astrometry_for_multiplets(multiplets_df)
            multiplets_df = evaluate_zero_pm_gate(multiplets_df, components_df, gdr3_df)
            multiplets_df = multiplets_df[multiplets_df["passes_zero_pm_gate"]].reset_index(drop=True)

        if not multiplets_df.empty:
            # Prioritize 4+ clean images first, then color-consistent / HESIOD / Wasserstein
            multiplets_df = multiplets_df.sort_values(
                by=["n_components_observed", "is_color_consistent", "hesiod_score_max", "g_mag_a"],
                ascending=[False, False, False, True],
                na_position="last",
            ).reset_index(drop=True)
            keep_ids = set(multiplets_df["lens_source_id"])
            components_df = components_df[components_df["lens_source_id"].isin(keep_ids)].reset_index(drop=True)

        if components_out is not None:
            components_out.parent.mkdir(parents=True, exist_ok=True)
            components_df.to_parquet(components_out, index=False)
        if multiplets_out is not None:
            multiplets_out.parent.mkdir(parents=True, exist_ok=True)
            multiplets_df.to_parquet(multiplets_out, index=False)
        return components_df, multiplets_df

    def fetch_zero_pm_double_candidates(
        self,
        *,
        limit_per_prong: int = 4500,
        min_sep_arcsec: float = 0.40,
        max_sep_arcsec: float = 2.50,
        min_g_mag_a: float = 16.2,
        max_g_mag: float = 20.65,
        max_delta_g_mag: float = 2.00,
        min_abs_b_deg: float = 20.0,
        min_both_g_mag_std: float = 0.048,
        min_hesiod_prong: float = 0.55,
        filter_zero_pm: bool = True,
        components_out: Path | None = None,
        multiplets_out: Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Sweep #7: Fetch all-South extragalactic zero-PM compact doubles (scored + unscored variable)."""
        seed_frames: list[pd.DataFrame] = []

        # Prong 7A: B-tree-indexed scan on variable quasar-flagged doubles (catches unscored HESIOD=NaN + scored)
        q_var = build_compact_double_gravlens_adql(
            limit=limit_per_prong,
            g_mag_min=min_g_mag_a,
            g_mag_max=min(max_g_mag, 20.45),
            min_n_obs=28,
            component_id=None,
            require_is_quasar=True,
            min_g_mag_std=min_both_g_mag_std,
        )
        df_var = _filter_extragalactic_south(self.run_adql(q_var), min_abs_b_deg=min_abs_b_deg)
        if not df_var.empty:
            seed_frames.append(df_var)

        # Prong 7B: Single-table B-tree scan on high-HESIOD spectral quasar doubles
        q_hes = build_compact_double_gravlens_adql(
            limit=limit_per_prong,
            g_mag_min=min_g_mag_a,
            g_mag_max=max_g_mag,
            min_n_obs=24,
            component_id=None,
            require_is_quasar=True,
            min_hesiod_score=max(min_hesiod_prong, 0.65),
        )
        df_hes = _filter_extragalactic_south(self.run_adql(q_hes), min_abs_b_deg=min_abs_b_deg)
        if not df_hes.empty:
            seed_frames.append(df_hes)

        seed_df = (
            pd.concat(seed_frames, ignore_index=True).drop_duplicates(subset=["lens_source_id", "source_id"])
            if seed_frames
            else pd.DataFrame()
        )
        raw_components_df = self._enrich_components(
            seed_df,
            expand_siblings=True,
            fetch_redshifts=False,
            fetch_combinations=False,
        )
        prelim_multiplets = build_multiplet_summary(
            raw_components_df,
            min_separation_arcsec=min_sep_arcsec,
            max_separation_arcsec=max_sep_arcsec,
            filter_transit_splits=True,
            min_observed_components=2,
            min_comp_n_obs=18,
            min_g_mag_a=min_g_mag_a,
            max_delta_g_mag=max_delta_g_mag,
        )
        if not prelim_multiplets.empty:
            # Compute dual-component variability stds BEFORE TAP redshift/combination/GDR3 joins!
            prelim_std_rows: list[dict[str, float | int]] = []
            for lid, grp in raw_components_df.groupby("lens_source_id"):
                ord_g = grp.sort_values(by=["g_mag", "g_flux"], ascending=[True, False], na_position="last")
                s_a = float(ord_g.iloc[0].get("g_mag_std", np.nan)) if len(ord_g) >= 1 else np.nan
                s_b = float(ord_g.iloc[1].get("g_mag_std", np.nan)) if len(ord_g) >= 2 else np.nan
                prelim_std_rows.append(
                    {
                        "lens_source_id": int(lid),
                        "min_std_tmp": float(min(s_a, s_b)) if (np.isfinite(s_a) and np.isfinite(s_b)) else 0.0,
                    }
                )
            prelim_multiplets = prelim_multiplets.merge(pd.DataFrame(prelim_std_rows), on="lens_source_id", how="left")
            dual_var_or_hes = (prelim_multiplets["min_std_tmp"] >= float(min_both_g_mag_std)) | (
                prelim_multiplets["hesiod_score_max"].fillna(0.0) >= 0.72
            )
            prelim_multiplets = prelim_multiplets[
                (prelim_multiplets["n_components_observed"] == 2)
                & (prelim_multiplets["any_is_quasar"])
                & (prelim_multiplets["is_color_consistent"])
                & dual_var_or_hes
            ].reset_index(drop=True)
        compact_ids = set(prelim_multiplets["lens_source_id"]) if not prelim_multiplets.empty else set()
        compact_comp_seed = (
            raw_components_df[raw_components_df["lens_source_id"].isin(compact_ids)].copy()
            if compact_ids
            else pd.DataFrame()
        )

        components_df = self._enrich_components(
            compact_comp_seed,
            expand_siblings=False,
            fetch_redshifts=True,
            fetch_combinations=True,
        )
        multiplets_df = build_multiplet_summary(
            components_df,
            min_separation_arcsec=min_sep_arcsec,
            max_separation_arcsec=max_sep_arcsec,
            filter_transit_splits=True,
            min_observed_components=2,
            min_comp_n_obs=18,
            min_g_mag_a=min_g_mag_a,
            max_delta_g_mag=max_delta_g_mag,
        )
        multiplets_df = multiplets_df[
            (multiplets_df["n_components_observed"] == 2) & (multiplets_df["is_color_consistent"])
        ].reset_index(drop=True)

        if not multiplets_df.empty and filter_zero_pm:
            gdr3_df = self.fetch_gdr3_astrometry_for_multiplets(multiplets_df, components_df=components_df)
            multiplets_df = evaluate_zero_pm_gate(multiplets_df, components_df, gdr3_df)
            multiplets_df = multiplets_df[multiplets_df["passes_zero_pm_gate"]].reset_index(drop=True)

        if not multiplets_df.empty:
            # Attach per-component variability stds so dual-varying time-delay leads sort cleanly
            std_rows: list[dict[str, float | int]] = []
            for lid, grp in components_df.groupby("lens_source_id"):
                ord_g = grp.sort_values(by=["g_mag", "g_flux"], ascending=[True, False], na_position="last")
                s_a = float(ord_g.iloc[0].get("g_mag_std", np.nan)) if len(ord_g) >= 1 else np.nan
                s_b = float(ord_g.iloc[1].get("g_mag_std", np.nan)) if len(ord_g) >= 2 else np.nan
                std_rows.append(
                    {
                        "lens_source_id": int(lid),
                        "g_mag_std_a": s_a,
                        "g_mag_std_b": s_b,
                        "min_g_mag_std_ab": float(min(s_a, s_b)) if (np.isfinite(s_a) and np.isfinite(s_b)) else np.nan,
                    }
                )
            multiplets_df = multiplets_df.merge(pd.DataFrame(std_rows), on="lens_source_id", how="left")
            multiplets_df = multiplets_df.sort_values(
                by=["is_color_consistent", "min_g_mag_std_ab", "hesiod_score_max", "g_mag_a"],
                ascending=[False, False, False, True],
                na_position="last",
            ).reset_index(drop=True)

            # Deduplicate bidirectional GravLens seed pairs within 2.5" on the sky
            kept_rows: list[int] = []
            seen_coords: list[tuple[float, float]] = []
            for idx_m, r_m in enumerate(multiplets_df.itertuples(index=False)):
                ra_m, dec_m = float(r_m.ra_center), float(r_m.dec_center)
                cos_m = float(np.cos(np.deg2rad(dec_m)))
                if all(
                    np.hypot((ra_m - ra_p) * cos_m * 3600.0, (dec_m - dec_p) * 3600.0) > 2.5
                    for ra_p, dec_p in seen_coords
                ):
                    kept_rows.append(idx_m)
                    seen_coords.append((ra_m, dec_m))
            multiplets_df = multiplets_df.iloc[kept_rows].reset_index(drop=True)
            keep_ids = set(multiplets_df["lens_source_id"])
            components_df = components_df[components_df["lens_source_id"].isin(keep_ids)].reset_index(drop=True)

        if components_out is not None:
            components_out.parent.mkdir(parents=True, exist_ok=True)
            components_df.to_parquet(components_out, index=False)
        if multiplets_out is not None:
            multiplets_out.parent.mkdir(parents=True, exist_ok=True)
            multiplets_df.to_parquet(multiplets_out, index=False)
        return components_df, multiplets_df
