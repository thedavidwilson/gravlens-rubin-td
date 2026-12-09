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
* **5 First-Ever Cosmological Time Delays (Plus Tentative Sparse-Epoch Benchmark #42):** Using our magnitude-space REML Gaussian-process engine on *Gaia* DR4 epoch photometry, we measured first-ever time delays for five well-sampled Southern lenses:
  * **J0504-2446:** $\Delta t_{AB} = -40.8 \pm 2.0\text{ d}$ ($\Delta\mathrm{BIC} = +42.9$)
  * **PS J2244-0550:** $\Delta t_{AB} = +36.2 \pm 9.0\text{ d}$ ($\Delta\mathrm{BIC} = +27.3$)
  * **GraL J0045-3937:** $\Delta t_{AB} = +34.6 \pm 5.0\text{ d}$ ($\Delta\mathrm{BIC} = +25.3$)
  * **J0209-3841:** $\Delta t_{AB} = +47.2 \pm 23.0\text{ d}$ ($\Delta\mathrm{BIC} = +21.8$)
  * **J1206-2543:** $\Delta t_{AB} = +95.9 \pm 19.0\text{ d}$ ($\Delta\mathrm{BIC} = +12.2$)
  * *(Plus tentative sparse-epoch delay on **Benchmark #42:** $\Delta t_{AB} = -32.0 \pm 5.1\text{ d}$, $N_B = 11$.)*
* **13 New Southern Follow-Up Candidates (Including Hubble-Confirmed `Dossier #11`):** We compiled `13` Southern lens dossiers, led by **`DR4Gaia055735.500-295936.06`** ($\theta_{AB} = 0.80''$, $z_{\mathrm{qsoc}} = 1.661$), which exhibits a tentative *Gaia* DR4 delay ($\Delta t_{AB} = +79.5 \pm 18.0\text{ d}$ from $N_B = 22$ transits) and a **public *HST* `ACS/WFC F814W` lensing-galaxy confirmation** (PID 17308; calibrated aperture `SNR = +28.1`, $r_A = 0.495''$, $r_B = 0.300''$, $\sigma_{\mathrm{cen}} = 0.020''$).
* **Four-Image Quad Modeling (`2M1134-2103`):** Simultaneous 4-image magnitude-space REML GP conditioning measures all three delays and their full `3x3` covariance ($\Delta t_{AC} = -3.8 \pm 2.6\text{ d}$, $\Delta t_{AB} = +19.0 \pm 3.1\text{ d}$, $\Delta t_{AD} = +43.6 \pm 3.1\text{ d}$; $\Delta\mathrm{BIC} = +83.1$, $\rho_{AB,AD} = +0.74$), matching the arrival order predicted by our `EPL + Shear` model (`0.21 mas` RMS) while our DR10 environment counter ($z_{\mathrm{AB}} \in [12, 21.5]$) independently detects its massive foreground galaxy group ($N_{120} = 104$, $\hat{\kappa}_{\mathrm{ext}} = +0.182 \pm 0.093$).
* **Two-Tier Hierarchical $H_0$ Measurement (`6` Clean Lenses Passing $|\Delta t|/\sigma_{\Delta t} \ge 3.0$):** Combining 34 DR10 $120''$ environment sightlines (`21,543` Tractor sources), calibrated red-sequence deflector photo-$z_d$, public *HST* deflector astrometry and light-profile ellipticities (`q_light`, `PA`), full quad delay covariance, and a 2-image quadrupole/shear systematic floor yields under a SLACS radial-slope prior:
  * **Tier 1 (Spectroscopic-$z_d$ Gold Tier, $N=2$ — `DES J0407-5006` + `SDSS J1335+0118`):** *H*<sub>0</sub> = 37.6<sup>+7.1</sup><sub>−6.2</sub> km s<sup>−1</sup> Mpc<sup>−1</sup> ($\mu_{\gamma'} = 2.02 \pm 0.06$).
  * **Tier 2 (Full Clean Sample, $N=6$, 8 delays):**
    $$H_0 = 43.4^{+7.9}_{-8.3}\text{ km s}^{-1}\text{ Mpc}^{-1}, \qquad \mu_{\gamma'} = 2.00 \pm 0.06$$
    (`3.04σ` from *Planck* 2018, `3.73σ` from SH0ES; unchanged to `<0.1` km s<sup>−1</sup> Mpc<sup>−1</sup> under *Planck* $\Omega_m \sim \mathcal{N}(0.315, 0.007^2)$).

### What These Results Mean

1. **Accounting for environments, parity, Einstein rings, and sparse-epoch systematics:** Correcting for foreground galaxy groups ($\kappa_{\mathrm{ext}}$) and full 3×3 delay covariance places 4-image quad `2M1134-2103` at 88.2<sup>+27.6</sup><sub>−25.8</sub> km s<sup>−1</sup> Mpc<sup>−1</sup>, while dynamic inner-saddle/outer-minimum parity assignment and pixel-level HST Einstein-ring modeling (`RingSNR = 75.6`, $\mathrm{PA}_{\mathrm{mass}} = 157.7^\circ$ vs. $\mathrm{PA}_{\mathrm{light}} = 155.3^\circ$) place spiral-host `J0504-2446` at 71.1<sup>+26.9</sup><sub>−30.0</sub> and `J1206-2543` at 70.3<sup>+32.0</sup><sub>−24.7</sub> km s<sup>−1</sup> Mpc<sup>−1</sup>—all in concordance with *Planck* and SH0ES. The lower combined Tier-2 median (*H*<sub>0</sub> = 43.4<sup>+7.9</sup><sub>−8.3</sub> km s<sup>−1</sup> Mpc<sup>−1</sup>) is pulled down by `SDSS J1335+0118` alone (30.7<sup>+7.4</sup><sub>−5.9</sub> km s<sup>−1</sup> Mpc<sup>−1</sup> from a flat sparse-epoch *Gaia* plateau at `+82.1 ± 9.0 d` vs. `56.0 ± 5.9 d` from 9-yr COSMOGRAIL monitoring); excluding `SDSS J1335+0118` yields *H*<sub>0</sub> = 57.8<sup>+8.5</sup><sub>−7.7</sub> km s<sup>−1</sup> Mpc<sup>−1</sup> (`1.12σ` from *Planck* 2018, `1.78σ` from SH0ES).
2. **Ready for Rubin Year-1 precision:** This benchmark demonstrates an end-to-end, automated Southern-sky engine already locked onto `35` targets (`gravlens-rubin watch-rubin`). As Rubin LSST adds dense `ugrizy` photometry over its first 1–2 years and spectroscopy confirms the `13` new dossiers, the combined sample will resolve sparse-epoch aliases and tighten the time-delay $H_0$ constraint without requiring proprietary monitoring campaigns.

---

## Detailed Documentation & Research Note

Explore the project in depth through the companion pages below:

| Document | What You Will Find |
| :--- | :--- |
| [**Research Note (PDF)**](paper/main.pdf) ([LaTeX Source](paper/main.tex) \| [Overleaf / arXiv Bundle](paper/overleaf_bundle.zip)) | Publication-formatted research note with all 8 full-width figures, Table 1, 6 HST quad models, pixel-level Einstein-ring fit, equations, and audited references. |
| [**Problem Statement & Literature Review**](docs/PROBLEM_AND_LITERATURE.md) | Why time-delay cosmography matters for the Hubble tension, historical bottlenecks, and full literature context. |
| [**Approach & Pipeline Architecture**](docs/APPROACH.md) | Step-by-step engineering walkthrough: *Gaia* TAP filtering, `JAX`/`tinygp` delay engine, `EPL + Shear`, HST cutouts, `model_router`, and `watch-rubin`. |
| [**Astrophysics & Statistical Methodology**](docs/SCIENCE.md) | Fermat potential, mass-sheet and radial-slope degeneracies, centroid error propagation, microlensing kernels, DCR, and hierarchical Bayesian $H_0$ equations. |
| [**Complete Experimental Results**](docs/RESULTS.md) | Full quantitative logs across all 7 Southern-sky sweeps, quad fits, HST recoveries, and $H_0$ sensitivity tests (Sections 1–13). |
| [**Follow-Up Candidate Dossiers**](docs/FOLLOWUP_DOSSIERS.md) | Coordinates, photometry, lensing-galaxy residuals, and delay measurements for all `13` Southern candidates. |
| [**Spectroscopic Observing Package**](docs/OBSERVING_PROPOSAL_TARGETS.md) ([CSV](configs/observing_proposal_targets.csv)) | Proposal-ready slit PAs, Southern visibility windows, target emission lines, and exposure times (`6.00 hr` on-source across `12` active targets). |
| [**Acronyms & Glossary**](docs/acronyms.md) | Alphabetical plain-English glossary of all astronomy, survey, instrumentation, statistical, and software acronyms used in this repository and paper. |

---

## Quickstart & CLI Commands

Install the Python 3.12 environment with `uv` and run the offline test suite (`45/45` tests):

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

# Run two-tier EPL + shear + DR10 kappa_ext hierarchical H0 inference
uv run gravlens-rubin infer-h0-hierarchy

# Run calibrated Gaia-anchored HST deflector astrometry & morphology fits
uv run gravlens-rubin fit-hst-astrometry

# Run pixel-level HST Einstein-ring EPL+Shear models
uv run gravlens-rubin fit-einstein-rings
```

All core astronomy, GP fitting, lens modeling, and cosmology commands run offline or against world-public survey APIs without any API keys. Set `GEMINI_API_KEY` in `.env` only if you want optional multimodal cutout triage or automated digest summaries.

---

## AI Transparency & Validation

This repository follows the generative-AI disclosure policies of **The Open Journal of Astrophysics (OJAp)** and **AAS Journals**:

* **No LLM Physics:** Every coupled `JAX`/`tinygp` GP time-delay fit, `SIE/EPL + Shear` Fermat solution, DESI DR10 $120''$ $\kappa_{\mathrm{ext}}$ calibration, HST PSF-subtracted centroid/morphology fit, red-sequence photo-$z_d$, and hierarchical Bayesian $H_0$ posterior is computed by deterministic, version-controlled Python code (`src/gravlens_rubin/`).
* **Optional Triage Only:** Optional multimodal cutout triage (`gemini-embedding-2`, `gemini-decision-1`) and routine watchlist summaries are governed by `model_router.py` and are never used to compute time delays, lens mass models, or cosmological parameters.
* **Verification:** All **45/45 automated `pytest` tests** pass offline (including regression tests for parity, regularization decoupling, full quad covariance, calibrated HST SNRs, magnitude-space REML nesting, and pixel-level Einstein rings), and all **18/18 references** in [`paper/references.bib`](paper/references.bib) are cited and audited against primary sources.
* **Research & Writing Assistance:** This work was conducted with assistance from Google Antigravity powered by Google Gemini models for pipeline software engineering, analysis scripts, documentation, and manuscript drafting; the author reviewed, edited, and takes full responsibility for all code, results, figures, and text.

### Citation & License

* **Citation:** See [`CITATION.cff`](CITATION.cff) for structured citation metadata (GitHub displays a **"Cite this repository"** button automatically).
* **License:** Pipeline code (`src/`, `tests/`) is released under the MIT License ([`LICENSE`](LICENSE)); documentation, catalogs, and manuscript figures are released under CC-BY-4.0.
