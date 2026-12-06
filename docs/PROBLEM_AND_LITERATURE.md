# Problem Statement & Literature Review

## 1. The Cosmological Problem: Measuring $H_0$ Without a Distance Ladder

Modern cosmology faces a persistent $5\sigma$ discrepancy in the present-day expansion rate of the Universe, the Hubble constant $H_0$. Early-Universe inference from the cosmic microwave background (CMB) under flat $\Lambda$CDM yields $H_0 = 67.4 \pm 0.5\text{ km s}^{-1}\text{ Mpc}^{-1}$ (Planck Collaboration 2020), whereas local Cepheid-calibrated Type Ia supernovae give $H_0 = 73.04 \pm 1.04\text{ km s}^{-1}\text{ Mpc}^{-1}$ (SH0ES; Riess et al. 2022). Resolving whether this disagreement points to unmodeled systematic errors or new physics beyond $\Lambda$CDM requires independent, one-step geometric distance measurements that bypass the local distance ladder altogether.

Strong-lensing time-delay cosmography provides exactly such a probe. When a foreground galaxy bends light from a distant, variable quasar into multiple images, light traveling along each path covers a different geometric distance and traverses a different gravitational potential. Intrinsic brightness fluctuations of the background quasar therefore appear in one lensed image days to months after another. Because this arrival-time delay $\Delta t_{ij}$ scales directly with the time-delay distance $D_{\Delta t} \propto H_0^{-1}$, combining measured time delays with a mass model of the foreground lens yields $H_0$ in a single geometric step.

---

## 2. Two Practical Bottlenecks

Despite its clean physical basis, time-delay cosmography has historically been limited to fewer than a dozen precision systems. Two practical bottlenecks explain why:

1. **Separating true lensed quasars from stellar blends in wide-field catalogs.**  
   Space-based astrometry from *Gaia* resolves sub-arcsecond pairs ($0.3''$ to $3.0''$) across the entire sky, but raw pair catalogs around quasars are heavily contaminated by chance alignments with foreground Milky Way stars. Confirming whether a compact pair is a genuine gravitational lens traditionally requires dedicated adaptive-optics imaging or slit spectroscopy on 4 m to 10 m telescopes.
2. **Measuring time delays without decade-long dedicated monitoring.**  
   Quasar variability is stochastic (well described by a damped random walk) and contaminated by uncorrelated brightness drifts caused by stars in the lensing galaxy moving across the line of sight (differential microlensing). Ground-based campaigns such as COSMOGRAIL required 5 to 15 years of dedicated 1 m to 2 m telescope monitoring to secure reliable delays for roughly 20–30 systems (Millon et al. 2020).

---

## 3. Why Now: Gaia DR4 `GravLens` Meets Rubin LSST

Two major public data streams coming online in 2026 break both bottlenecks at once:

* **ESA *Gaia* DR4 `GravLens` (Galluccio, Delchambre, et al. 2026, [arXiv:2612.05683v1](https://arxiv.org/abs/2612.05683v1)):** Releases a curated all-sky catalog of resolved multiplets around quasars (`gaiadr4.gravitational_lens_candidates`) with sub-milliarcsecond astrometry and epoch photometry.
* **Vera C. Rubin Observatory Legacy Survey of Space and Time (LSST):** Delivers deep, multi-band (`ugrizy`) time-domain alerts across the Southern sky ($\delta \le +5^\circ$) distributed in near real time through community brokers such as Fink (Möller et al. 2021).

At the same time, archival wide-field surveys (DESI Legacy Imaging Surveys DR10, Dey et al. 2019; `unWISE`; and public *Hubble Space Telescope* cutouts) already cover the Southern sky with deep optical/near-infrared photometry and multi-year baseline light curves. By uniting these public datasets inside a lightweight, reproducible workflow, we can screen compact pairs with high purity, measure first-ever time delays immediately, and prepare a live Southern watchlist for incoming Rubin Year-1 alerts.

---

## 4. Literature Review

### 4.1 Foundations of Time-Delay Cosmography & Lens Mass Modeling
* **Kormann, Schneider, & Bartelmann (1994), *A&A* 284, 285:** Derived the analytical lensing potential and deflection angles for the Singular Isothermal Ellipsoid (SIE), which remains the standard baseline mass profile for early-type galaxy lenses.
* **Kochanek (2002), *ApJ* 578, 25:** Quantified how the mass-profile slope $\gamma'$ and lens-galaxy centroid uncertainty propagate into time-delay $H_0$ estimates, showing that two-image doubles depend strongly on accurate deflector astrometry and that steeper mass profiles shorten predicted delays.
* **Tessore & Metcalf (2015), *A&A* 580, A79:** Introduced a fast, closed-form analytical solution for the Elliptical Power-Law (EPL) deflection field via Gauss hypergeometric series, enabling rapid likelihood evaluations across variable radial slopes $\gamma'$ without numerical 2D quadrature.
* **Birrer et al. (2020), *TDCOSMO IV*, *A&A* 643, A165:** Demonstrated that relaxing rigid mass-profile assumptions exposes the mass-sheet degeneracy (MSD), shifting the time-delay $H_0$ precision unless external convergence $\kappa_{\mathrm{ext}}$, stellar kinematics, or hierarchical population priors on the mass-profile slope are modeled jointly.

### 4.2 Time-Delay Measurement & Unresolved Variability
* **Millon et al. (2020), *COSMOGRAIL XIX*, *A&A* 640, A105:** Compiled decade-long optical monitoring light curves and curve-shifting delays for 18 lensed quasars, establishing standard benchmarks for separating intrinsic quasar variability from slow microlensing trends.
* **Laguna-Miralles et al. (2026), *QUELLS*, [arXiv:2611.38153v1](https://arxiv.org/abs/2611.38153v1):** Showed that coupled Gaussian-process damped random walk (DRW) models can detect lensing time-delay echoes even in blended, unresolved light curves, motivating our coupled multi-band DRW + Matérn-5/2 microlensing likelihood.
* **Temple & Lister (2026), *MNRAS* (`10.1093/mnras/stag2112`, [arXiv:2611.07161v1](https://arxiv.org/abs/2611.07161v1)):** Measured Differential Chromatic Refraction (DCR) directly in LSST Camera commissioning data. Because quasars have strong emission lines and blue continua, DCR shifts their apparent centroid along the parallactic angle as a function of airmass and filter; separating this astrometric shift from true flux-ratio variability is essential when analyzing unresolved Rubin alerts.

### 4.3 Surveys, Redshifts, and Individual Benchmark Systems
* **Dey et al. (2019), *AJ* 157, 168:** Overview of the DESI Legacy Imaging Surveys, providing the `griz` Tractor catalogs and deep DECam imaging we use for lens-galaxy detection, astrometry, and $120''$ line-of-sight environment overdensity ($\kappa_{\mathrm{ext}}$) measurements.
* **Zhou et al. (2021), *MNRAS* 501, 3309:** Calibrated photometric redshifts for DESI Luminous Red Galaxies (LRGs) from `griz` + `W1` colors, informing our red-sequence deflector photo-$z_d$ estimator.
* **Möller et al. (2021), *MNRAS* 501, 3272:** Described the Fink alert broker architecture that serves public Rubin LSST `diaObject` and forced-photometry light curves via REST API.
* **Inada et al. (2003), *PASJ* 56, 399; Eigenbrod et al. (2006), *COSMOGRAIL III*, *A&A* 451, 759; Oguri et al. (2004); Rusu et al. (2019), *MNRAS* 486, 4987:** Discovery, spectroscopic deflector redshifts, and environment studies of Southern and equatorial benchmark lenses (including `SDSS J1335+0118`, $z_d = 0.440$, and the four-image diamond quad `2M1134-2103` hosted in a rich foreground galaxy group) that anchor our validation and hierarchical $H_0$ analysis.

---

## Related Documentation

* [Project Overview (README)](../README.md)
* [Engineering & Pipeline Approach](APPROACH.md)
* [Astrophysics & Statistical Methodology](SCIENCE.md)
* [Complete Experimental Results (Sections 1–12)](RESULTS.md)
* [Unconfirmed Follow-Up Dossiers (#1–#13)](FOLLOWUP_DOSSIERS.md)
* [Research Note (PDF)](../paper/main.pdf) | [LaTeX Source](../paper/main.tex)
