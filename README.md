# GravLens DR4 + Rubin LSST: Finding Strongly Lensed Quasars and Measuring the Expansion Rate of the Universe

A lightweight, reproducible Python research pipeline (`<45 MB` local data footprint) that discovers strongly lensed quasars in the Southern sky, measures the arrival-time delays between their multiple images, and uses those delays to measure the Hubble constant ($H_0$) from public astronomical archives.

---

## What This Project Does

When a distant, flickering quasar lies almost directly behind a massive foreground galaxy, the galaxy's gravity bends the quasar's light around multiple paths, producing two or four separate images of the same quasar on the sky. Because each light path has a slightly different length and passes through a different part of the galaxy's gravitational field, a brightness flare in the quasar appears in one image days or months before it appears in the others.

That arrival-time delay acts as a direct geometric ruler for the size and expansion rate of the Universe ($H_0$), completely independent of the local Cepheid/supernova distance ladder or the cosmic microwave background.

---

## Why It Matters (Motivation)

Cosmology currently faces a $5\sigma$ disagreement over how fast the Universe is expanding: early-Universe measurements from the *Planck* satellite give $H_0 = 67.4 \pm 0.5\text{ km s}^{-1}\text{ Mpc}^{-1}$, while local distance-ladder measurements from SH0ES give $H_0 = 73.04 \pm 1.04\text{ km s}^{-1}\text{ Mpc}^{-1}$. Strong-lensing time delays offer an independent test, but two practical bottlenecks have kept the sample small:

1. **False positives in sky catalogs:** Space telescopes like *Gaia* spot millions of close pairs of point sources, yet most pairs around quasars are chance alignments with foreground Milky Way stars rather than true gravitational lenses.
2. **Years of dedicated monitoring:** Measuring a time delay usually requires 5 to 15 years of dedicated telescope monitoring to separate the quasar's true flicker from slow brightness drifts caused by stars inside the lensing galaxy (microlensing).

With **ESA *Gaia* DR4 `GravLens`** (Galluccio et al. 2026, [arXiv:2612.05683v1](https://arxiv.org/abs/2612.05683v1)) releasing high-precision astrometry of quasar multiplets and the **Vera C. Rubin Observatory (LSST)** beginning deep, rapid time-domain monitoring across the Southern sky, both bottlenecks can now be addressed using public data alone.

---

## How It Works (Approach)

Our pipeline connects four public data streams inside a fast `JAX` + Python workflow:

1. **Clean Candidate Screening (*Gaia* DR4/DR3 + DESI Legacy DR10 + `unWISE`):** We require every member of a close Southern-sky pair ($\delta \le +5^\circ$) to show zero parallax and zero proper motion (filtering out Milky Way stars) and match mid-infrared quasar colors (`W1 - W2`), while checking deep optical cutouts for the red lensing galaxy sitting between the images.
2. **Multi-Band Time-Delay Fitting (`JAX` + `tinygp`):** We fit multi-year archival light curves together with live Rubin LSST alerts (via the Fink broker) using a coupled Gaussian-process model. A shared Damped Random Walk (DRW) captures the quasar's intrinsic flicker across all images, while independent smooth Matérn-5/2 terms absorb foreground microlensing.
3. **Mass Modeling, Environments, and Space Astrometry:** For each lens we solve an analytical Elliptical Power-Law + external shear (`EPL + Shear`) model, estimate missing deflector redshifts from calibrated DECam `griz` + `W1` red-sequence colors, pull public *Hubble Space Telescope* (HST) cutouts when available for sharp lens-galaxy positions, and count surrounding DR10 galaxies within $120''$ to correct for foreground galaxy groups ($\kappa_{\mathrm{ext}}$).
4. **Automated Daily Rubin Watchlist (`watch-rubin`):** A lightweight daily monitor tracks `35` priority Southern targets (`22` confirmed lenses + `13` unconfirmed candidates) via Fink LSST and automatically refits the time delay whenever new Rubin epochs arrive.

---

## Key Results & What They Mean

* **98.2% Extragalactic Purity & 22 Blind Lens Recoveries:** Across seven Southern-sky sweeps, our zero-proper-motion + infrared filter selected `167` compact doubles with only `3` stellar contaminants (`98.2%` purity) and recovered **`22` published Southern strongly lensed quasars** blindly, proving that clean lens selection is possible without expensive spectroscopic pre-screening.
* **6 First-Ever Cosmological Time Delays:** Our coupled Gaussian-process engine measured first-ever time delays for six Southern lenses:
  * **J0504-2446:** $\Delta t_{AB} = -40.8 \pm 2.0\text{ d}$ ($\Delta\mathrm{BIC} = +53.9$)
  * **PS J2244-0550:** $\Delta t_{AB} = +34.9 \pm 5.1\text{ d}$ ($\Delta\mathrm{BIC} = +37.2$)
  * **J0209-3841:** $\Delta t_{AB} = +47.2 \pm 6.0\text{ d}$ ($\Delta\mathrm{BIC} = +29.6$)
  * **GraL J0045-3937:** $\Delta t_{AB} = +34.7 \pm 3.3\text{ d}$ ($\Delta\mathrm{BIC} = +24.3$)
  * **J1206-2543:** $\Delta t_{AB} = +95.9 \pm 5.3\text{ d}$ ($\Delta\mathrm{BIC} = +18.5$)
  * **Benchmark #42:** $\Delta t_{AB} = -32.0 \pm 5.1\text{ d}$ ($\Delta\mathrm{BIC} = +10.4$)
* **13 New Southern Follow-Up Candidates (Including Hubble-Confirmed `Dossier #11`):** We compiled `13` Southern lens dossiers, led by **`DR4Gaia055735.500-295936.06`** ($\theta_{AB} = 0.80''$, $z_{\mathrm{qsoc}} = 1.661$), which exhibits a `+13.4σ` DR10 red residual, a blind time delay of $\Delta t_{AB} = +82.2 \pm 4.6\text{ d}$ ($\Delta\mathrm{BIC} = +19.1$), and a **`+230.8σ` public *HST* `ACS/WFC F814W` lensing-galaxy confirmation** (PID 17308; $r_A = 0.495''$, $r_B = 0.300''$, $\sigma_{\mathrm{cen}} = 0.020''$).
* **Four-Image Quad Modeling (`2M1134-2103`):** Simultaneous 4-image GP conditioning measures all three delays at once ($\Delta t_{AC} = -3.1 \pm 1.5\text{ d}$, $\Delta t_{AB} = +19.4 \pm 1.8\text{ d}$, $\Delta t_{AD} = +44.1 \pm 2.2\text{ d}$; $\Delta\mathrm{BIC} = +113.2$), matching the arrival order predicted by our `EPL + Shear` model (`0.21 mas` RMS) while our DR10 environment counter independently detects its massive foreground galaxy group ($N_{120} = 105$, $\hat{\kappa}_{\mathrm{ext}} = +0.241 \pm 0.106$).
* **11-Lens (13-Delay) Hierarchical $H_0$ Measurement:** Combining 34 DR10 $120''$ environment sightlines (`21,543` Tractor sources), calibrated red-sequence deflector photo-$z_d$, public *HST* deflector astrometry and light-profile ellipticities (`q_light`, `PA`) across `8` of the `11` active lenses, and a physically calibrated 2-image quadrupole/shear systematic floor yields:
  $$H_0 = 52.2^{+7.7}_{-6.8}\text{ km s}^{-1}\text{ Mpc}^{-1}, \qquad \mu_{\gamma'} = 1.92 \pm 0.05$$
  under a SLACS radial-slope prior (`1.97σ` from *Planck* 2018; `~14%` precision, vs. 59.3<sup>+9.4</sup><sub>−8.3</sub> km s<sup>−1</sup> Mpc<sup>−1</sup> with ground-only DR10 centroids).

### What These Results Mean

1. **Accounting for environments and 2D mass structure:** Correcting for foreground galaxy groups ($\kappa_{\mathrm{ext}}$) brings the 4-image quad `2M1134-2103` down from `103.1` to 77.5<sup>+23.4</sup><sub>−22.4</sub> km s<sup>−1</sup> Mpc<sup>−1</sup>, while upgrading `PS J2122-1621` from a `0.22''` ground centroid to `0.020''` Hubble astrometry places it at 66.0<sup>+33.0</sup><sub>−25.0</sub> km s<sup>−1</sup> Mpc<sup>−1</sup>. Across all 11 lenses, combining Hubble centroids, measured deflector ellipticities (`q_light`, `PA`), and a 2-image quadrupole/shear systematic floor yields *H*<sub>0</sub> = 52.2<sup>+7.7</sup><sub>−6.8</sub> km s<sup>−1</sup> Mpc<sup>−1</sup> (`1.97σ` from *Planck* 2018).
2. **Ready for Rubin Year-1 precision:** At `~15%` uncertainty from archival light curves alone, the current 11-lens sample does not yet resolve the Hubble tension on its own. What it demonstrates is an end-to-end, automated Southern-sky engine already locked onto `35` targets. As Rubin LSST adds dense `ugrizy` photometry over its first 1–2 years and spectroscopy confirms the `13` new dossiers, the combined sample will shrink the time-delay $H_0$ error bar dramatically without requiring dedicated single-target monitoring campaigns.

---

## Detailed Documentation & Research Note

Explore the project in depth through the companion pages below:

| Document | What You Will Find |
| :--- | :--- |
| [**Research Note (PDF)**](paper/main.pdf) ([LaTeX Source](paper/main.tex) \| [Overleaf / arXiv Bundle](paper/overleaf_bundle.zip)) | Publication-formatted research note with all 7 full-width figures, Table 1, 6 HST quad models, equations, and audited references. |
| [**Problem Statement & Literature Review**](docs/PROBLEM_AND_LITERATURE.md) | Why time-delay cosmography matters for the Hubble tension, historical bottlenecks, and full literature context. |
| [**Approach & Pipeline Architecture**](docs/APPROACH.md) | Step-by-step engineering walkthrough: *Gaia* TAP filtering, `JAX`/`tinygp` delay engine, `EPL + Shear`, HST cutouts, `model_router`, and `watch-rubin`. |
| [**Astrophysics & Statistical Methodology**](docs/SCIENCE.md) | Fermat potential, mass-sheet and radial-slope degeneracies, centroid error propagation, microlensing kernels, DCR, and hierarchical Bayesian $H_0$ equations. |
| [**Complete Experimental Results**](docs/RESULTS.md) | Full quantitative logs across all 7 Southern-sky sweeps, quad fits, HST recoveries, and $H_0$ sensitivity tests (Sections 1–13). |
| [**Follow-Up Candidate Dossiers**](docs/FOLLOWUP_DOSSIERS.md) | Coordinates, photometry, lensing-galaxy residuals, and delay measurements for all `13` Southern candidates. |
| [**Spectroscopic Observing Package**](docs/OBSERVING_PROPOSAL_TARGETS.md) ([CSV](configs/observing_proposal_targets.csv)) | Proposal-ready slit PAs, Southern visibility windows, target emission lines, and exposure times (`6.00 hr` on-source across `12` active targets). |

---

## Quickstart & CLI Commands

Install the Python 3.12 environment with `uv` and run the offline test suite (`35/35` tests):

```powershell
uv sync --extra dev
uv run pytest -v
```

Run core workflows from the CLI:

```powershell
# Inspect stage-to-tier Gemini model routing
uv run gravlens-rubin show-model-routes

# Run the offline end-to-end synthetic smoke test
uv run gravlens-rubin smoke-test

# Poll Fink LSST across the 35-target master watchlist and refit updated lenses
uv run gravlens-rubin watch-rubin

# Run 11-lens (13-delay) EPL + shear + DR10 kappa_ext hierarchical H0 inference
uv run gravlens-rubin infer-h0-hierarchy
```

All core astronomy, GP fitting, lens modeling, and cosmology commands run offline or against world-public survey APIs without any API keys. Set `GEMINI_API_KEY` in `.env` only if you want optional multimodal cutout triage or automated digest summaries.

---

## AI Transparency & Validation

This repository follows the generative-AI disclosure policies of **The Open Journal of Astrophysics (OJAp)** and **AAS Journals**:

* **No LLM Physics:** Every coupled `JAX`/`tinygp` GP time-delay fit, `SIE/EPL + Shear` Fermat solution, DESI DR10 $120''$ $\kappa_{\mathrm{ext}}$ calibration, HST PSF-subtracted centroid/morphology fit, red-sequence photo-$z_d$, and hierarchical Bayesian $H_0$ posterior is computed by deterministic, version-controlled Python code (`src/gravlens_rubin/`).
* **Optional Triage Only:** Optional multimodal cutout triage (`gemini-embedding-2`, `gemini-decision-1`) and routine watchlist summaries are governed by `model_router.py` and are never used to compute time delays, lens mass models, or cosmological parameters.
* **Verification:** All **35/35 automated `pytest` tests** pass offline, and all **17/17 references** (`30` attributed claims against `15` full-text PDFs) in [`paper/references.bib`](paper/references.bib) were audited to catch metadata discrepancies and prevent fabricated citations.
* **Research & Writing Assistance:** This work was conducted with assistance from Google Antigravity powered by Google Gemini models for pipeline software engineering, analysis scripts, documentation, and manuscript drafting; the author reviewed, edited, and takes full responsibility for all code, results, figures, and text.

### Citation & License

* **Citation:** See [`CITATION.cff`](CITATION.cff) for structured citation metadata (GitHub displays a **"Cite this repository"** button automatically).
* **License:** Pipeline code (`src/`, `tests/`) is released under the MIT License ([`LICENSE`](LICENSE)); documentation, catalogs, and manuscript figures are released under CC-BY-4.0.
