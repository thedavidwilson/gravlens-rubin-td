# GravLens DR4 + Rubin LSST Strong-Lensing Time Delays & Hierarchical $H_0$

A laptop-scale (`<45 MB` local data footprint) Python research pipeline that combines public **ESA Gaia DR4 `GravLens`** quasar multiplets, **Vera C. Rubin Observatory** live `ugrizy` alerts (via Fink LSST), **DESI Legacy Survey DR10** imaging, and archival **HST** cutouts to discover strongly lensed quasars, measure cosmological time delays, and infer the Hubble constant $H_0$.

---

## Headline Results

* **22 Blind Published Strong-Lens Recoveries:** Across seven Southern-sky sweeps ($\delta \le +5^\circ$), zero-parallax/zero-proper-motion Gaia DR3 screening plus Legacy DR10 Tractor and `unWISE` forced photometry achieves **98.2% extragalactic purity** (`167` compact doubles; only `3` stellar contaminants) and recovers **22 published Southern strongly lensed quasars** blindly.
* **6 First-Ever Cosmological Time Delays:** Coupled JAX (`tinygp`) multi-band Damped Random Walk (DRW) + Matérn-5/2 differential microlensing Gaussian process fits deliver first-ever time delays for **J0504-2446** ($\Delta t_{AB} = -40.8 \pm 2.0\text{ d}$, $\Delta\mathrm{BIC} = +53.9$), **PS J2244-0550** ($+34.9 \pm 5.1\text{ d}$, $+37.2$), **J0209-3841** ($+47.2 \pm 6.0\text{ d}$, $+29.6$), **GraL J0045-3937** ($+34.7 \pm 3.3\text{ d}$, $+24.3$), **J1206-2543** ($+95.9 \pm 5.3\text{ d}$, $+18.5$), and **Benchmark #42** ($-32.0 \pm 5.1\text{ d}$, $+10.4$).
* **13 Unconfirmed Southern Follow-Up Dossiers (`docs/FOLLOWUP_DOSSIERS.md`):** Led by **DR4Gaia055735.500-295936.06** (`2903331715240526592`; $\theta_{AB} = 0.80''$, $z_{\mathrm{qsoc}} = 1.661$, `+13.4σ` red lensing-galaxy residual, and blind delay $\Delta t_{AB} = +82.2 \pm 4.6\text{ d}$, $\Delta\mathrm{BIC} = +19.1$).
* **Four-Image Quad Modeling (`2M1134-2103`):** Simultaneous 4-image GP conditioning yields $\Delta\mathrm{BIC} = +113.2$ ($\Delta t_{AC} = -3.1 \pm 1.5\text{ d}$, $\Delta t_{AB} = +19.4 \pm 1.8\text{ d}$, $\Delta t_{AD} = +44.1 \pm 2.2\text{ d}$), matching the arrival order predicted by our `SIE/EPL + Shear` model (`0.21 mas` RMS) and directly recovering its massive foreground galaxy group in DR10 (`N120 = 105`, $\hat{\kappa}_{\mathrm{ext}} = +0.241 \pm 0.106$).
* **11-Lens (13-Delay) Hierarchical $H_0$ Constraint:** Combining 33 DR10 $120''$ environment sightlines (`20,750` Tractor sources), calibrated red-sequence deflector photo-$z_d$, and an `+83.7σ` public HST `WFC3/IR F160W` deflector detection in `PS J2244-0550` yields:
  $$H_0 = 59.3^{+9.4}_{-8.3}\text{ km s}^{-1}\text{ Mpc}^{-1}, \qquad \mu_{\gamma'} = 1.97 \pm 0.06$$
  under a SLACS slope prior (`0.86σ` from Planck 2018; `1.45σ` from SH0ES).

Detailed experiment logs, candidate dossiers, and the LaTeX preprint draft live in [`docs/RESULTS.md`](docs/RESULTS.md), [`docs/FOLLOWUP_DOSSIERS.md`](docs/FOLLOWUP_DOSSIERS.md), and [`paper/main.tex`](paper/main.tex).

---

## Project Layout

```text
gravlens-rubin-td/
├── configs/
│   ├── pipeline.yaml                     # Survey, DRW, Gemini, and model_router settings
│   ├── time_delay_cosmology_manifest.csv # 17-lens cosmology & DR10 kappa_ext manifest (11 active)
│   ├── southern_quads_manifest.csv       # 7 Southern quadruple lenses for N-image GP + SIE/EPL fits
│   └── rubin_master_watchlist.csv        # 35-target live Rubin watchlist (22 lenses + 13 dossiers)
├── docs/
│   ├── RESEARCH_PLAN.md                  # Scientific methodology & validation protocol
│   ├── RESULTS.md                        # Complete sweep logs (Sections 1-12)
│   └── FOLLOWUP_DOSSIERS.md              # 13 unconfirmed Southern follow-up dossiers
├── paper/
│   ├── main.tex                          # ApJ/MNRAS-ready LaTeX manuscript
│   ├── references.bib                    # BibTeX bibliography
│   └── figures/                          # 6 publication figures
├── src/gravlens_rubin/
│   ├── config.py / model_router.py       # YAML config + stage-aware Gemini tier routing
│   ├── io_gaia.py / io_rubin.py / io_legacy.py # Gaia DR4 TAP, Fink LSST, and Legacy DR10 clients
│   ├── astrometry.py / stamps.py         # Centroid-axis alignment, DCR checks, 30x30 FITS cutouts
│   ├── drw_model.py                      # JAX + tinygp 2-image and N-image DRW + Matérn-5/2 GP
│   ├── lens_mass.py / lens_photoz.py     # Analytical SIE/EPL + shear Fermat solver & DR10 photo-z
│   ├── lens_environment.py / cosmology.py # DR10 120'' kappa_ext & hierarchical (H0, mu_gamma')
│   ├── gemini_triage.py / rubin_watch.py # Multimodal cutout triage & incremental Rubin monitor
│   └── cli.py                            # Typer CLI (`gravlens-rubin`)
└── tests/                                # 34 offline deterministic unit & integration tests
```

---

## Quickstart & Key Commands

Install the Python 3.12 environment with `uv`:

```powershell
uv sync --extra dev
uv run pytest -v
```

Common CLI workflows:

```powershell
# Inspect stage-to-tier Gemini model routing (keeps routine steps on low/specialized tiers)
uv run gravlens-rubin show-model-routes

# Run the offline end-to-end synthetic smoke test
uv run gravlens-rubin smoke-test

# Poll Fink LSST across the 35-target master watchlist and selectively re-fit updated lenses
uv run gravlens-rubin watch-rubin

# Run 11-lens (13-delay) EPL + shear + DR10 kappa_ext hierarchical H0 inference
uv run gravlens-rubin infer-h0-hierarchy
```

Set `GEMINI_API_KEY` in `.env` (from [Google AI Studio](https://aistudio.google.com/apikey)) only if you want live `gemini-embedding-2`, `gemini-decision-1`, or `model_router` digest calls; all core astronomy, GP fitting, lens modeling, and cosmology commands run offline or against world-public survey APIs without an API key.

---

## Key References

* **Gaia DR4 `GravLens`:** Galluccio, L., Delchambre, L., et al. (2026), *Gaia Data Release 4: A catalogue of sources around quasars to search for strongly lensed quasars*, https://arxiv.org/abs/2612.05683v1
* **Rubin LSST DCR:** Temple, M. J. & Lister, P. N. (2026), *Detection of Differential Chromatic Refraction with LSST Camera data*, https://arxiv.org/abs/2611.07161v1
* **Unresolved DRW Echoes:** Laguna-Miralles, J., Belokurov, V., Cranmer, M., Price, J., & Koposov, S. E. (2026), *QUELLS: Detecting Strong-Lensing Echoes in Unresolved Quasar Light Curves*, https://arxiv.org/abs/2611.38153v1
* **Hierarchical Time-Delay Cosmography:** Birrer, S., et al. (2020), *TDCOSMO IV*, A&A 643, A165; Tessore, N. & Metcalf, R. B. (2015), A&A 580, A79
