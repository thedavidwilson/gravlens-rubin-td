# Approach & Pipeline Architecture

This project is designed to run on a standard laptop with a `<45 MB` local data footprint, querying only public astronomical archives and running all statistical inference in Python (`JAX` + `tinygp`). Rather than downloading terabytes of raw survey pixels, every stage fetches compact catalog rows, small `30" x 30"` FITS cutouts, or targeted light curves on demand.

---

## 1. End-to-End Pipeline Flow

```text
  Gaia DR4 GravLens + DR3 Zero-PM TAP Query (Southern Sky, dec <= +5 deg)
                                 |
                                 v
        DESI Legacy DR10 Tractor + unWISE W1-W2 Color Triage
            (98.2% extragalactic purity; 22 blind published lenses)
                                 |
          +----------------------+----------------------+
          |                                             |
          v                                             v
   Time-Domain Variability                    Lens Geometry & Environment
   - ZTF / Gaia / DECam / Fink LSST           - DR10 & public HST HAPCut cutouts
   - Coupled JAX tinygp DRW + Matern-5/2      - Calibrated griz+W1 red-sequence z_d
   - 2-image (M1/M2) & 4-image N-image GP     - 120" DR10 N120 -> kappa_ext prior
          |                                             |
          +----------------------+----------------------+
                                 |
                                 v
      Analytical EPL + External Shear Fermat Potential Solver
        -> Joint Hierarchical Bayesian Inference of (H0, mu_gamma')
                                 |
                                 v
      Automated Daily Rubin LSST Watchlist Monitor (`watch-rubin`)
        (35 targets: 22 confirmed lenses + 13 unconfirmed dossiers)
```

---

## 2. Candidate Selection: Dual-Prong Zero-PM Screening

Raw *Gaia* multiplets around quasars suffer heavily from chance alignments with foreground Milky Way stars. We eliminate over `98%` of stellar contamination before fitting any light curves using a two-stage catalog filter (`src/gravlens_rubin/io_gaia.py`, `src/gravlens_rubin/io_legacy.py`):

1. **Zero-Parallax / Zero-Proper-Motion *Gaia* Screening:** Every component of a candidate pair ($0.3'' \le \theta_{AB} \le 3.5''$, Southern sky $\delta \le +5^\circ$) must be consistent with zero parallax and zero proper motion within astrometric errors, removing foreground disk and halo stars directly at the TAP query level.
2. **Legacy DR10 Tractor + `unWISE` Infrared Triage:** Cross-matching against DESI Legacy Survey DR10 (`griz`) and `unWISE` (`W1`, `W2`) checks for:
   * QSO-like mid-infrared excess (`W1 - W2 > 0.5` mag, Stern-style AGN criterion) to rule out low-redshift star-forming galaxies and binary white dwarfs.
   * Color consistency between images A and B (accounting for modest reddening by the foreground lens galaxy).
   * Presence of a red (`g - r`, `r - z`, `z - W1`) extended residual between the point sources indicating the lensing galaxy itself.

Across seven Southern-sky sweeps, this filter selected `167` compact doubles with **`98.2%` extragalactic purity** (only `3` stellar contaminants), blindly recovering **`22` published Southern strongly lensed quasars** and uncovering **`13` unconfirmed high-priority dossiers** (`docs/FOLLOWUP_DOSSIERS.md`).

---

## 3. Coupled Multi-Band Gaussian Process Time-Delay Engine

To extract time delays from sparse, irregularly sampled multi-band light curves without overfitting microlensing drifts, we implemented a fully differentiable `JAX` + `tinygp` engine (`src/gravlens_rubin/drw_model.py`):

* **Intrinsic Quasar Variability (`DRW`):** All lensed images share a single latent Damped Random Walk (Ornstein-Uhlenbeck) covariance kernel parameterized by amplitude $\sigma_{\mathrm{DRW}}$ and damping timescale $\tau_{\mathrm{DRW}}$, evaluated at time-shifted coordinates $t_i - \Delta t_i$.
* **Differential Microlensing (`Matérn-5/2`):** Each image carries an independent, smooth Matérn-5/2 Gaussian process kernel to absorb slow, uncorrelated brightness variations caused by stars in the foreground lens galaxy.
* **Model Comparison (`M1` vs. `M2`):** For every candidate pair we compare the coupled time-delay model (`M2`) against a zero-delay or uncoupled baseline (`M1`) using the Bayesian Information Criterion ($\Delta\mathrm{BIC}$) and profile-likelihood delay scans across $[-150, +150]\text{ d}$.
* **Four-Image Quad Extension:** For quadruple lenses such as `2M1134-2103`, the same kernel structure conditions all four images (`A`, `B`, `C`, `D`) simultaneously in a single block covariance matrix, solving for all three independent delays ($\Delta t_{AB}$, $\Delta t_{AC}$, $\Delta t_{AD}$) jointly.

---

## 4. Lens Geometry, HST Cutouts, Red-Sequence Photo-$z_d$, and $\kappa_{\mathrm{ext}}$

Converting a time delay into $H_0$ requires four physical inputs for each lens:

1. **Lens-Galaxy Astrometry (`src/gravlens_rubin/stamps.py`):** We extract `30" x 30"` Legacy DR10 `griz` FITS cutouts and subtract the quasar PSF components to measure the deflector centroid. When available, we query public *Hubble Space Telescope* (HST) `HAPCut` cutouts via MAST; for example, recovering an **`+83.7σ`** lens galaxy in `PS J2244-0550` from public `WFC3/IR F160W` imaging (Program 17455) at $r_A = 0.591''$, $r_B = 0.443''$.
2. **Deflector Redshift (`src/gravlens_rubin/lens_photoz.py`):** For lenses lacking a spectroscopic deflector redshift, we estimate $z_d$ from DECam `griz` + `W1` red-sequence colors calibrated against spectroscopic Luminous Red Galaxies, propagating the photo-$z_d$ uncertainty directly into the time-delay distance likelihood.
3. **Line-of-Sight External Convergence (`src/gravlens_rubin/lens_environment.py`):** Using DESI DR10 Tractor catalogs within a $120''$ aperture around each lens plus control sightlines across the Southern sky (`33` sightlines and `20,750` Tractor sources in total), we measure local galaxy number-count overdensities $N_{120}$ and map them to an external convergence prior $\hat{\kappa}_{\mathrm{ext}}$ (e.g., directly detecting the massive foreground galaxy group around `2M1134-2103` at $N_{120} = 105$, $\hat{\kappa}_{\mathrm{ext}} = +0.241 \pm 0.106$).
4. **Analytical `EPL + Shear` Mass Solver (`src/gravlens_rubin/lens_mass.py`):** Using the Tessore & Metcalf (2015) analytical power-law deflection equations plus external shear $(\gamma_{\mathrm{ext}}, \phi_{\mathrm{ext}})$, we solve for the Fermat potential difference $\Delta\phi_{ij}(\gamma')$ across each lens and propagate centroid, photo-$z_d$, and $\kappa_{\mathrm{ext}}$ uncertainties into the hierarchical `(H0, mu_gamma')` posterior (`src/gravlens_rubin/cosmology.py`).

---

## 5. Stage-Aware LLM Routing & Automated Rubin Monitoring

* **Quota-Safe Multimodal Triage (`src/gravlens_rubin/model_router.py`, `src/gravlens_rubin/gemini_triage.py`):** Optional Gemini API calls for cutout triage and digest generation are routed by task complexity via `configs/pipeline.yaml` (`model_router:`), keeping routine batch triage on lightweight specialized tiers while reserving high-reasoning models strictly for complex synthesis. All core astronomy, GP fitting, and cosmology commands run completely offline or against public survey APIs with zero API keys.
* **Incremental Rubin LSST Monitor (`src/gravlens_rubin/rubin_watch.py`):** The `gravlens-rubin watch-rubin` CLI command polls the public Fink LSST REST API across our 35-target master watchlist (`configs/rubin_master_watchlist.csv`: 22 confirmed lenses + 13 unconfirmed dossiers), tracks new `diaSource` and forced-photometry epochs incrementally, and automatically triggers 12-year baseline GP time-delay refits only for targets that gain new Rubin observations. A recurring daily schedule runs this check automatically at `08:00` local time.

---

## 6. Verification & Reproducibility

Every core module is covered by deterministic offline tests in `tests/` (`34/34` passing via `uv run pytest -v`), verifying:
* Synthetic time-delay recovery and `M1`/`M2` BIC separation.
* Four-image quad GP conditioning and arrival-order consistency.
* `SIE/EPL + Shear` Fermat potential accuracy and mass-sheet scaling.
* Red-sequence deflector photo-$z_d$ calibration and uncertainty propagation.
* Incremental `watch-rubin` state persistence and selective refitting.
* Stage-to-tier `model_router` dispatch.

---

## Related Documentation

* [Project Overview (README)](../README.md)
* [Problem Statement & Literature Review](PROBLEM_AND_LITERATURE.md)
* [Astrophysics & Statistical Methodology](SCIENCE.md)
* [Complete Experimental Results (Sections 1–12)](RESULTS.md)
* [Unconfirmed Follow-Up Dossiers (#1–#13)](FOLLOWUP_DOSSIERS.md)
* [Research Note (PDF)](../paper/main.pdf) | [LaTeX Source](../paper/main.tex)
