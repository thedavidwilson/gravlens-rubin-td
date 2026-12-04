"""World-public Rubin Observatory LSST alert broker clients (Fink REST API & Pitt-Google BigQuery).

Fink LSST API base: https://api.lsst.fink-portal.org
Pitt-Google BigQuery table: pitt-alert-broker.lsst.alerts_v11_1
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd

from gravlens_rubin.config import RubinConfig

CutoutKind = Literal["Science", "Template", "Difference"]

DEFAULT_FINK_SOURCE_COLUMNS = ",".join(
    [
        "r:diaObjectId",
        "r:diaSourceId",
        "r:midpointMjdTai",
        "r:band",
        "r:ra",
        "r:dec",
        "r:raErr",
        "r:decErr",
        "r:psfFlux",
        "r:psfFluxErr",
        "r:scienceFlux",
        "r:scienceFluxErr",
        "r:templateFlux",
        "r:templateFluxErr",
        "r:snr",
        "r:extendedness",
        "r:isDipole",
        "r:dipoleAngle",
        "r:dipoleLength",
        "r:dipoleChi2",
        "r:dipoleFluxDiff",
        "r:centroid_flag",
        "r:glint_trail",
    ]
)

DEFAULT_FINK_FP_COLUMNS = ",".join(
    [
        "r:diaObjectId",
        "r:diaForcedSourceId",
        "r:midpointMjdTai",
        "r:band",
        "r:psfFlux",
        "r:psfFluxErr",
        "r:scienceFlux",
        "r:scienceFluxErr",
    ]
)


def normalize_fink_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip Fink namespace prefixes ('r:', 'i:', 'v:', 'd:') into clean canonical column names."""
    if df.empty:
        return df.copy()
    rename_map: dict[str, str] = {}
    for col in df.columns:
        if ":" in col:
            _, suffix = col.split(":", 1)
            if suffix not in df.columns and suffix not in rename_map.values():
                rename_map[col] = suffix
    return df.rename(columns=rename_map)


class FinkLSSTClient:
    """Polite REST client for the world-public Fink LSST Alert Broker API."""

    def __init__(self, cfg: RubinConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        self.base_url = cfg.fink_base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=cfg.timeout_seconds,
            headers={"User-Agent": "gravlens-rubin-td/0.1.0"},
        )
        self._last_request_ts = 0.0

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> FinkLSSTClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _throttle(self) -> None:
        if self.cfg.request_delay_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.cfg.request_delay_seconds:
            time.sleep(self.cfg.request_delay_seconds - elapsed)
        self._last_request_ts = time.monotonic()

    def _post_with_retry(self, endpoint: str, payload: dict, *, max_retries: int = 3) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            self._throttle()
            try:
                response = self._client.post(f"{self.base_url}{endpoint}", json=payload)
                if response.status_code in (502, 503, 504) and attempt + 1 < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                return response
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Fink request to {endpoint} failed after {max_retries} attempts.")

    def _post_json_df(self, endpoint: str, payload: dict) -> pd.DataFrame:
        response = self._post_with_retry(endpoint, payload)
        if not response.content or response.content.strip() in (b"[]", b"{}", b""):
            return pd.DataFrame()
        return normalize_fink_columns(pd.read_json(io.BytesIO(response.content)))

    def conesearch(
        self,
        ra_deg: float,
        dec_deg: float,
        *,
        radius_arcsec: float | None = None,
    ) -> pd.DataFrame:
        """Query Fink LSST objects within `radius_arcsec` of (ra_deg, dec_deg)."""
        radius = radius_arcsec if radius_arcsec is not None else self.cfg.conesearch_radius_arcsec
        payload = {
            "ra": f"{ra_deg:.7f}",
            "dec": f"{dec_deg:.7f}",
            "radius": f"{radius:.2f}",
            "output-format": "json",
        }
        return self._post_json_df("/api/v1/conesearch", payload)

    def fetch_sources(
        self,
        dia_object_id: int | str,
        *,
        columns: str = DEFAULT_FINK_SOURCE_COLUMNS,
    ) -> pd.DataFrame:
        """Fetch diaSource alert history (including centroid & dipole metrics) for a diaObjectId."""
        payload = {
            "diaObjectId": str(dia_object_id),
            "columns": columns,
            "output-format": "json",
        }
        return self._post_json_df("/api/v1/sources", payload)

    def fetch_forced_photometry(
        self,
        dia_object_id: int | str,
        *,
        columns: str = DEFAULT_FINK_FP_COLUMNS,
    ) -> pd.DataFrame:
        """Fetch 12-month trailing Rubin forced photometry for a diaObjectId."""
        payload = {
            "diaObjectId": str(dia_object_id),
            "columns": columns,
            "output-format": "json",
        }
        return self._post_json_df("/api/v1/fp", payload)

    def fetch_cutout_fits(
        self,
        dia_source_id: int | str,
        *,
        kind: CutoutKind = "Difference",
    ) -> bytes:
        """Download a single 30x30 FITS postage stamp ('Science', 'Template', or 'Difference')."""
        payload = {
            "diaSourceId": str(dia_source_id),
            "kind": kind,
            "output-format": "FITS",
        }
        response = self._post_with_retry("/api/v1/cutouts", payload)
        return response.content

    def download_cutout_triplet(
        self,
        dia_source_id: int | str,
        out_dir: Path,
        *,
        overwrite: bool = False,
    ) -> dict[str, Path]:
        """Download Science, Template, and Difference FITS cutouts for a diaSourceId."""
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for kind in ("Science", "Template", "Difference"):
            target_path = out_dir / f"{dia_source_id}_{kind.lower()}.fits"
            if overwrite or not target_path.exists():
                fits_bytes = self.fetch_cutout_fits(dia_source_id, kind=kind)
                target_path.write_bytes(fits_bytes)
            paths[kind.lower()] = target_path
        return paths

    def match_multiplets(
        self,
        multiplets_df: pd.DataFrame,
        *,
        max_targets: int = 50,
        download_stamps: bool = False,
        stamps_dir: Path | None = None,
        max_stamps_per_target: int = 2,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Cone-match Gaia GravLens multiplets to Fink LSST alerts & forced photometry."""
        all_sources: list[pd.DataFrame] = []
        all_fp: list[pd.DataFrame] = []

        subset = multiplets_df.head(max_targets)
        for idx, row in enumerate(subset.itertuples(index=False), start=1):
            lens_id = int(row.lens_source_id)
            try:
                cone = self.conesearch(float(row.ra_center), float(row.dec_center))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (401, 403):
                    raise
                continue
            except Exception:
                continue
            if cone.empty or "diaObjectId" not in cone.columns:
                continue

            unique_obj_ids = cone["diaObjectId"].dropna().astype(str).unique().tolist()
            lens_src_frames: list[pd.DataFrame] = []
            for obj_id in unique_obj_ids:
                try:
                    src_df = self.fetch_sources(obj_id)
                except Exception:
                    src_df = pd.DataFrame()
                if not src_df.empty:
                    src_df["lens_source_id"] = lens_id
                    all_sources.append(src_df)
                    lens_src_frames.append(src_df)

                try:
                    fp_df = self.fetch_forced_photometry(obj_id)
                except Exception:
                    fp_df = pd.DataFrame()
                if not fp_df.empty:
                    fp_df["lens_source_id"] = lens_id
                    all_fp.append(fp_df)

            if download_stamps and stamps_dir is not None and lens_src_frames:
                combined_src = pd.concat(lens_src_frames, ignore_index=True)
                if "diaSourceId" in combined_src.columns:
                    rank_col = "snr" if "snr" in combined_src.columns else "psfFlux"
                    top_epochs = (
                        combined_src.assign(_abs_rank=combined_src[rank_col].abs())
                        .sort_values("_abs_rank", ascending=False)
                        .drop_duplicates(subset=["diaSourceId"])
                        .head(max_stamps_per_target)
                    )
                    target_stamp_dir = stamps_dir / str(lens_id)
                    for sid in top_epochs["diaSourceId"].dropna().astype(str):
                        try:
                            self.download_cutout_triplet(sid, target_stamp_dir)
                        except Exception:
                            continue
            print(
                f"[{idx}/{len(subset)}] lens={lens_id} objs={len(unique_obj_ids)} "
                f"sources={sum(len(f) for f in lens_src_frames)}",
                flush=True,
            )

        sources_out = pd.concat(all_sources, ignore_index=True) if all_sources else pd.DataFrame()
        fp_out = pd.concat(all_fp, ignore_index=True) if all_fp else pd.DataFrame()
        return sources_out, fp_out


def build_pitt_google_xmatch_sql(
    gravlens_bq_table: str,
    *,
    alerts_table: str = "pitt-alert-broker.lsst.alerts_v11_1",
    match_radius_arcsec: float = 4.5,
    min_publish_timestamp: str = "2025-01-01 00:00:00 UTC",
) -> str:
    """Generate a cost-efficient BigQuery spatial cross-match SQL query for Pitt-Google alerts."""
    # Exact angular distance on Earth-radius sphere in BigQuery GEOGRAPHY (1 deg = 111195.08 m)
    radius_m = match_radius_arcsec / 3600.0 * 111195.08
    return f"""-- Cross-match Gaia DR4 GravLens candidates against Pitt-Google Rubin LSST alerts
-- Uses BigQuery GEOGRAPHY ST_DWITHIN and partition pruning on kafkaPublishTimestamp.
WITH candidates AS (
  SELECT
    lens_source_id,
    ra_center,
    dec_center,
    sep_ab_arcsec,
    pa_ab_deg,
    ST_GEOGPOINT(
      CASE WHEN ra_center > 180.0 THEN ra_center - 360.0 ELSE ra_center END,
      dec_center
    ) AS cand_geog
  FROM `{gravlens_bq_table}`
),
alerts AS (
  SELECT
    kafkaPublishTimestamp,
    alertId,
    diaSource.diaObjectId AS diaObjectId,
    diaSource.diaSourceId AS diaSourceId,
    diaSource.midpointMjdTai AS midpointMjdTai,
    diaSource.band AS band,
    diaSource.ra AS ra,
    diaSource.dec AS dec,
    diaSource.raErr AS raErr,
    diaSource.decErr AS decErr,
    diaSource.psfFlux AS psfFlux,
    diaSource.psfFluxErr AS psfFluxErr,
    diaSource.scienceFlux AS scienceFlux,
    diaSource.scienceFluxErr AS scienceFluxErr,
    diaSource.snr AS snr,
    diaSource.extendedness AS extendedness,
    diaSource.isDipole AS isDipole,
    diaSource.dipoleAngle AS dipoleAngle,
    diaSource.dipoleLength AS dipoleLength,
    diaSource.dipoleChi2 AS dipoleChi2,
    ST_GEOGPOINT(
      CASE WHEN diaSource.ra > 180.0 THEN diaSource.ra - 360.0 ELSE diaSource.ra END,
      diaSource.dec
    ) AS alert_geog
  FROM `{alerts_table}`
  WHERE kafkaPublishTimestamp >= TIMESTAMP('{min_publish_timestamp}')
    AND diaSource.diaObjectId IS NOT NULL
)
SELECT
  c.lens_source_id,
  c.ra_center,
  c.dec_center,
  c.sep_ab_arcsec,
  c.pa_ab_deg,
  a.alertId,
  a.diaObjectId,
  a.diaSourceId,
  a.midpointMjdTai,
  a.band,
  a.ra,
  a.dec,
  a.raErr,
  a.decErr,
  a.psfFlux,
  a.psfFluxErr,
  a.scienceFlux,
  a.scienceFluxErr,
  a.snr,
  a.extendedness,
  a.isDipole,
  a.dipoleAngle,
  a.dipoleLength,
  a.dipoleChi2,
  ST_DISTANCE(c.cand_geog, a.alert_geog) / 111195.08 * 3600.0 AS sep_from_center_arcsec
FROM candidates AS c
JOIN alerts AS a
  ON ST_DWITHIN(c.cand_geog, a.alert_geog, {radius_m:.3f})
ORDER BY c.lens_source_id, a.midpointMjdTai;
"""
