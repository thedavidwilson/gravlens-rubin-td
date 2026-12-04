-- Pitt-Google BigQuery Cross-Match Template for Gaia DR4 GravLens Multiplets
-- 1. Upload data/raw/gaia_gravlens_multiplets.parquet to your BigQuery dataset as
--    `<YOUR_GCP_PROJECT>.gravlens_dr4.multiplets`.
-- 2. Run this query in BigQuery (fits comfortably in Google Cloud's 1 TB/month free tier
--    when scoped to recent partitions or dec/healpix subsets).
-- 3. Export the small matched result (<50 MB) to data/raw/rubin_matched_alerts.parquet.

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
  FROM `YOUR_GCP_PROJECT.gravlens_dr4.multiplets`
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
    prvDiaForcedSources,
    ST_GEOGPOINT(
      CASE WHEN diaSource.ra > 180.0 THEN diaSource.ra - 360.0 ELSE diaSource.ra END,
      diaSource.dec
    ) AS alert_geog
  FROM `pitt-alert-broker.lsst.alerts_v11_1`
  WHERE kafkaPublishTimestamp >= TIMESTAMP('2025-07-01 00:00:00 UTC')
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
  ON ST_DWITHIN(c.cand_geog, a.alert_geog, 139.0)  -- ~4.5 arcsec angular radius
ORDER BY c.lens_source_id, a.midpointMjdTai;
