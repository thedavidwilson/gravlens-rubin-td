"""ESA Gaia DR4 GravLens TAP ADQL client and multiplet geometry builder.

Targets the verified Gaia DR4 GravLens schema (arXiv:2612.05683v1):
- gaiadr4.grav_lens_component
- gaiadr4.grav_lens_combination
- gaiadr4.grav_lens_observation
- gaiadr4.grav_lens_redshift
"""

from __future__ import annotations

import io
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


def build_gravlens_adql(cfg: GaiaConfig, *, limit: int | None = None) -> str:
    """Build an ADQL query joining Gaia DR4 GravLens components with spectral/redshift metrics."""
    row_limit = limit if limit is not None else cfg.query_limit
    select_cols = ",\n    ".join(f"c.{col}" for col in GRAVLENS_COMPONENT_COLUMNS)
    return f"""SELECT TOP {int(row_limit)}
    {select_cols},
    z.redshift_qsoc,
    z.redshift_qsoc_prob,
    z.redshift_ugc
FROM gaiadr4.grav_lens_component AS c
LEFT OUTER JOIN gaiadr4.grav_lens_redshift AS z
    ON c.source_id = z.source_id
WHERE c.dec BETWEEN {cfg.dec_min_deg:.4f} AND {cfg.dec_max_deg:.4f}
  AND c.n_components BETWEEN {int(cfg.min_components)} AND {int(cfg.max_components)}
  AND c.g_mag BETWEEN {cfg.g_mag_min:.2f} AND {cfg.g_mag_max:.2f}
  AND c.n_obs >= {int(cfg.min_n_obs)}
ORDER BY c.lens_source_id, c.component_id"""


def build_gravlens_combination_adql(lens_source_ids: list[int]) -> str:
    """Build an ADQL query fetching pairwise spectral similarity metrics for selected systems."""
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
    """Build an ADQL query fetching Gaia DR4 2014-2020 transit-level epoch photometry."""
    return f"""SELECT
    lens_source_id,
    source_id,
    transit_id,
    component_id,
    observation_id,
    ra,
    ra_error,
    dec,
    dec_error,
    g_flux,
    g_flux_error,
    g_mag,
    bp_flux,
    rp_flux,
    epoch
FROM gaiadr4.grav_lens_observation
WHERE lens_source_id = {int(lens_source_id)}
ORDER BY component_id, epoch"""


def build_multiplet_summary(
    components_df: pd.DataFrame,
    *,
    min_separation_arcsec: float = 0.25,
    max_separation_arcsec: float = 6.0,
) -> pd.DataFrame:
    """Collapse component-level GravLens rows into one geometry summary row per lens_source_id.

    Components are sorted brightest-first (lowest g_mag, breaking ties by highest g_flux) so
    Component A is the primary image and Component B is the brightest secondary image.
    """
    if components_df.empty:
        return pd.DataFrame(
            columns=[
                "lens_source_id",
                "name",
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
                "hesiod_score_max",
                "any_is_quasar",
                "redshift_qsoc",
                "max_sep_arcsec",
            ]
        )

    records: list[dict] = []
    for lens_id, grp in components_df.groupby("lens_source_id", sort=False):
        if len(grp) < 2:
            continue
        ordered = grp.sort_values(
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

        # Maximum separation from primary across all components in the multiplet
        dra_all = (ordered["ra"].to_numpy(dtype=float) - ra_a) * cos_dec * 3600.0
        ddec_all = (ordered["dec"].to_numpy(dtype=float) - dec_a) * 3600.0
        max_sep = float(np.max(np.hypot(dra_all, ddec_all)))

        if not (min_separation_arcsec <= sep_ab <= max_separation_arcsec):
            continue

        g_flux_a = float(comp_a["g_flux"]) if pd.notna(comp_a.get("g_flux")) else np.nan
        g_flux_b = float(comp_b["g_flux"]) if pd.notna(comp_b.get("g_flux")) else np.nan
        g_mag_a = float(comp_a["g_mag"]) if pd.notna(comp_a.get("g_mag")) else np.nan
        g_mag_b = float(comp_b["g_mag"]) if pd.notna(comp_b.get("g_mag")) else np.nan

        if np.isfinite(g_flux_a) and g_flux_a > 0 and np.isfinite(g_flux_b):
            flux_ratio = float(g_flux_b / g_flux_a)
        elif np.isfinite(g_mag_a) and np.isfinite(g_mag_b):
            flux_ratio = float(10.0 ** (-0.4 * (g_mag_b - g_mag_a)))
        else:
            flux_ratio = np.nan

        # Flux-weighted multiplet center (falls back to simple mean)
        weights = ordered["g_flux"].to_numpy(dtype=float)
        if np.all(np.isfinite(weights)) and np.sum(weights) > 0:
            ra_center = float(np.average(ordered["ra"].to_numpy(dtype=float), weights=weights))
            dec_center = float(np.average(ordered["dec"].to_numpy(dtype=float), weights=weights))
        else:
            ra_center = float(ordered["ra"].mean())
            dec_center = float(ordered["dec"].mean())

        hesiod_vals = ordered.get("hesiod_score_mean", pd.Series(dtype=float)).dropna()
        redshift_vals = ordered.get("redshift_qsoc", pd.Series(dtype=float)).dropna()
        is_qso_series = ordered.get("is_quasar", pd.Series(dtype=bool)).fillna(False)

        records.append(
            {
                "lens_source_id": int(lens_id),
                "name": str(comp_a.get("name", "") or ""),
                "n_components_observed": int(len(ordered)),
                "n_components_catalog": int(comp_a.get("n_components", len(ordered))),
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
                "sep_ab_arcsec": sep_ab,
                "pa_ab_deg": pa_ab,
                "flux_ratio_ba": flux_ratio,
                "delta_g_mag": float(g_mag_b - g_mag_a)
                if np.isfinite(g_mag_a) and np.isfinite(g_mag_b)
                else np.nan,
                "hesiod_score_max": float(hesiod_vals.max()) if not hesiod_vals.empty else np.nan,
                "any_is_quasar": bool(is_qso_series.any()),
                "redshift_qsoc": float(redshift_vals.iloc[0]) if not redshift_vals.empty else np.nan,
                "max_sep_arcsec": max_sep,
            }
        )

    return pd.DataFrame(records)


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

    def run_adql(self, query: str) -> pd.DataFrame:
        """Execute a synchronous ADQL query against ESA Gaia TAP and return a DataFrame."""
        response = self._client.post(
            self.cfg.tap_sync_url,
            data={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "QUERY": query,
            },
        )
        response.raise_for_status()
        text = response.text.strip()
        if not text:
            return pd.DataFrame()
        return pd.read_csv(io.StringIO(text))

    def fetch_candidates(
        self,
        *,
        limit: int | None = None,
        components_out: Path | None = None,
        multiplets_out: Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch GravLens components, summarize multiplet geometry, and optionally save Parquet."""
        query = build_gravlens_adql(self.cfg, limit=limit)
        components_df = self.run_adql(query)
        multiplets_df = build_multiplet_summary(
            components_df,
            min_separation_arcsec=self.cfg.min_separation_arcsec,
            max_separation_arcsec=self.cfg.max_separation_arcsec,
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
        return self.run_adql(build_gravlens_observations_adql(lens_source_id))
