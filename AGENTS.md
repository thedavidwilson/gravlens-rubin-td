# AGENTS.md — GravLens DR4 + Rubin Alerts Strong Lensing Project

## Project Mission
Confirm strongly lensed quasar candidates and measure cosmological time delays ($\Delta t$) by combining **Gaia DR4 `GravLens`** space-resolved component geometry (`arXiv:2612.05683v1`) with **Vera C. Rubin Observatory** live world-public `ugrizy` alerts, trailing forced photometry, and 30×30 FITS difference-image cutouts.

## Scientific & Data Rules
1. **World-Public Data First**: Default strictly to 100% world-public endpoints:
   - ESA Gaia DR4 TAP (`https://gea.esac.esa.int/tap-server/tap/sync`): `gaiadr4.grav_lens_component`, `gaiadr4.grav_lens_combination`, `gaiadr4.grav_lens_observation`, `gaiadr4.grav_lens_redshift`.
   - Fink LSST Public Alert Broker (`https://api.lsst.fink-portal.org/api/v1/{conesearch,sources,fp,cutouts}`).
   - Pitt-Google BigQuery (`pitt-alert-broker.lsst.alerts_v11_1`) for bulk SQL pre-filtering.
   - Never assume proprietary Rubin Science Platform (`DP1`/`DP2`) access unless `RSP_ACCESS_TOKEN` is explicitly supplied.
2. **Laptop Footprint Discipline (<150 MB)**: Push coordinate, magnitude, and multiplet cuts server-side in ADQL/SQL. Store local tables as compressed Parquet (`data/raw/`, `data/processed/`) and cache only selected candidate cutouts (`data/stamps/`).
3. **Control-Sample Calibration**: Following `QUELLS` (`arXiv:2611.38153v1`), never rely solely on analytic Gaussian-Process false-positive thresholds for DRW time-delay significance; always calibrate $\Delta\ln\mathcal{L}$ and $\Delta\mathrm{BIC}$ against matched unlensed single-quasar controls and validate recovery on the 63 confirmed / 27 time-delay Gaia DR4 `GravLens` benchmark systems.
4. **DCR Hygiene**: Account for Differential Chromatic Refraction (`arXiv:2611.07161v1`) in $u, g, r$ astrometry (airmass + parallactic angle direction) before interpreting sub-arcsecond centroid shifts as lensed-image flickering.

## Google AI & Compute Stack Rules
1. **Local Physics in JAX (`tinygp`)**: Enable 64-bit floating point (`jax_enable_x64=True`) for Gaussian Process likelihoods. Target CPU-vectorized execution (`jax.jit`, `jax.vmap`) suitable for a multi-core Windows laptop without requiring a discrete GPU.
2. **Current `google-genai` SDK Only (`>=3.5.0`)**:
   - Multimodal stamp embeddings: `gemini-embedding-2` via `client.models.embed_content` (`types.Part.from_bytes(..., mime_type="image/png")`, `output_dimensionality=768`).
   - Calibrated stamp triage: `gemini-decision-1` via `genai.Client(http_options={"api_version": "v1beta"})` and `client.decisions.create` (0 output tokens; atomic `noul`, `choice`, and `score` questions).
   - Candidate research dossiers: `gemini-4-argon` or `gemini-4-hydrogen` via `client.interactions.create`.
   - **Never** use deprecated SDKs (`google-generativeai`) or legacy models (`gemini-2.5-*`, `gemini-2.0-*`, `gemini-1.5-*`).
3. **Secrets Safety**: Never commit `.env` or print `GEMINI_API_KEY` / `RSP_ACCESS_TOKEN` values to logs, stdout, or artifacts.

## Code & Testing Standards
- Use `uv run pytest` and `uv run ruff check src tests` after edits.
- Keep external network and Gemini API calls cleanly injectable/mockable so `gravlens-rubin smoke-test` and `pytest` always run deterministically offline.
