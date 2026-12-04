# Confirming Strongly Lensed Quasars & Time Delays (`GravLens` DR4 + Rubin Alerts)

A laptop-scale (<150 MB) astrophysics research pipeline combining **ESA Gaia DR4 `GravLens`** space-resolved quasar multiplets with **Vera C. Rubin Observatory** world-public `ugrizy` alerts, **JAX (`tinygp`)** multi-band Damped Random Walk (DRW) time-delay modeling, and **Google Gemini (`gemini-embedding-2` + `gemini-decision-1`)** multimodal cutout triage.

---

## Scientific Gap & Motivation

* **Gaia DR4 `GravLens` (`arXiv:2612.05683v1`, Dec 2026):** Clustered Gaia transit-level detections around 4.6 million quasars independently of the standard cross-match, confirming **63 high-confidence strong lenses (27 with time delays)** while leaving thousands of fainter/blended candidate multiplets unconfirmed near Gaia's photometric depth limit ($G \sim 20.7$).
* **Rubin Observatory Live `ugrizy` Alerts (World-Public Prompt Products):** Reach ~3.5 magnitudes deeper ($r \sim 24.5$) in the Southern sky with 6-band variability, 12-month trailing forced photometry, 30×30 FITS Science/Template/Difference cutouts, and astrometric **difference-image centroid shifts** whenever individual lensed images flicker.
* **Key Advantage over Blind Echo Searches:** Unlike `QUELLS` (`arXiv:2611.38153v1`), which searches blindly for delayed echoes in unresolved light curves, Gaia DR4 `GravLens` supplies the **exact space-resolved component positions, separation vector, flux ratios, and `HESIOD`/Wasserstein spectral diagnostics** up front. Combined with **Differential Chromatic Refraction (DCR)** checks (`arXiv:2611.07161v1`), we can separate true off-center lensed image flickering from single-quasar variability, host-galaxy subtraction artifacts, and atmospheric refraction shifts.

---

## Architecture & Pipeline Stages

```text
ESA Gaia DR4 TAP (gaiadr4.grav_lens_component / combination / redshift)
        │  ADQL server-side multiplet & footprint filter (<50 MB Parquet)
        ▼
Rubin Public Alert Brokers (Fink LSST REST API  |  Pitt-Google BigQuery alerts_v11_1)
        │  Cone search + 12-mo forced photometry + 30×30 FITS Science/Template/Diff stamps
        ▼
┌─────────────────────────────────┬──────────────────────────────────┐
│  Astrometry & DCR Diagnostics   │   JAX + tinygp Multi-Band DRW    │
│  • Gaia-to-Rubin centroid shift │   • Resolved pair & blended-echo │
│  • PA alignment along A–B axis  │     GP time-delay likelihood     │
│  • Parallactic DCR projection   │   • Microlensing nuisance drift  │
│    (arXiv:2611.07161v1)         │   • ΔBIC vs. unlensed control    │
└─────────────────────────────────┴──────────────────────────────────┘
        │                                          │
        └────────────────────┬─────────────────────┘
                             ▼
           Google Gemini Multimodal Stamp Triage
           • Composite PNG triplet + Gaia DR4 component overlay
           • gemini-embedding-2  → 768-d morphology clustering & similarity
           • gemini-decision-1   → calibrated artifact vs. off-center flicker probabilities
           • gemini-4-argon      → candidate vetting dossiers (optional)
```

---

## Project Layout

```text
gravlens-rubin-td/
├── AGENTS.md                   # Antigravity project rules & scientific conventions
├── CITATION.cff                # Machine-readable software & literature citation
├── LICENSE                     # MIT License
├── pyproject.toml              # uv-managed Python 3.12 dependencies
├── configs/pipeline.yaml       # Footprint, broker, DRW grid, and Gemini settings
├── docs/
│   ├── RESEARCH_PLAN.md        # 6-phase scientific methodology & validation protocol
│   ├── RESULTS.md              # Experiment log, benchmark recovery & candidate tables
│   └── ci-workflow-template.yml # GitHub Actions CI template (move to .github/workflows/ci.yml once workflow scope is enabled)
├── scripts/
│   └── pitt_google_xmatch.sql  # BigQuery SQL template for pitt-alert-broker.lsst.alerts_v11_1
├── src/gravlens_rubin/
│   ├── config.py               # Pydantic configuration loader
│   ├── io_gaia.py              # ESA Gaia DR4 GravLens TAP client + multiplet builder
│   ├── io_rubin.py             # Fink LSST REST API + Pitt-Google BigQuery client
│   ├── astrometry.py           # Centroid-shift PA alignment & DCR (parallactic) diagnostics
│   ├── drw_model.py            # JAX + tinygp multi-band DRW time-delay inference & simulator
│   ├── stamps.py               # 30×30 FITS loader, dipole metrics & Gaia-overlaid triplet PNGs
│   ├── gemini_triage.py        # gemini-embedding-2, gemini-decision-1 & gemini-4-argon client
│   └── cli.py                  # Typer CLI (`gravlens-rubin`)
└── tests/                      # Unit & integration tests (offline deterministic)
```

---

## Quickstart

### 1. Install Environment (`uv`)
```powershell
cd C:\Users\theda\.gemini\antigravity\scratch\gravlens-rubin-td
uv sync --extra dev
```
*(Add `--extra bigquery` if you want to run queries directly against Pitt-Google BigQuery.)*

### 2. Configure Credentials (Optional for Offline Smoke Test)
Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (from [Google AI Studio](https://aistudio.google.com/apikey)) to enable live `gemini-embedding-2` and `gemini-decision-1` calls:
```powershell
Copy-Item .env.example .env
```

### 3. Run the Offline End-to-End Smoke Test
Generates a realistic synthetic Gaia DR4 multiplet, multi-band Rubin `ugrizy` light curves with an injected $\Delta t = 35\text{ d}$ delay, and synthetic 30×30 FITS Science/Template/Difference cutouts—then runs astrometry/DCR checks, JAX `tinygp` DRW time-delay recovery, composite stamp rendering, and (dry-run or live) Gemini triage:
```powershell
uv run gravlens-rubin smoke-test
```

### 4. Run Live Survey Pipeline Steps
```powershell
# 1. Fetch Southern Gaia DR4 GravLens candidate multiplets from ESA TAP
uv run gravlens-rubin fetch-gaia --limit 2000

# 2. Cross-match against world-public Rubin alerts via Fink LSST API (and download FITS stamps)
uv run gravlens-rubin match-rubin --max-targets 50 --download-stamps

# 3. Fit multi-band DRW time delays locally in JAX (tinygp)
uv run gravlens-rubin fit-delays

# 4. Embed & triage 30x30 Rubin difference stamps with gemini-embedding-2 + gemini-decision-1
uv run gravlens-rubin triage-stamps
```

---

## Key References
* **Gaia DR4 `GravLens`:** Galluccio, L., Delchambre, L., et al. (2026), *Gaia Data Release 4: A catalogue of sources around quasars to search for strongly lensed quasars*, https://arxiv.org/abs/2612.05683v1
* **Rubin LSST DCR:** Temple, M. J. & Lister, P. N. (2026), *Detection of Differential Chromatic Refraction with LSST Camera data*, https://arxiv.org/abs/2611.07161v1
* **Unresolved DRW Echo Calibration:** Laguna-Miralles, J., Belokurov, V., Cranmer, M., Price, J., & Koposov, S. E. (2026), *QUELLS: Detecting Strong-Lensing Echoes in Unresolved Quasar Light Curves*, https://arxiv.org/abs/2611.38153v1
