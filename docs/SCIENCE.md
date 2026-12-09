# Astrophysics & Statistical Methodology

[← Back to Project Overview](../README.md) · [Results](RESULTS.md) · [Approach & Pipeline](APPROACH.md) · [Acronyms](acronyms.md)

---

This document explains the gravitational-lensing physics, time-series statistics, and hierarchical Bayesian inference underlying the pipeline in `src/gravlens_rubin/`.

---

## 1. Strong Gravitational Lensing & the Fermat Potential

When light from a background quasar at redshift $z_s$ passes near a massive foreground galaxy at redshift $z_d$, spacetime curvature deflects the rays into multiple images at angular positions $\boldsymbol{\theta}_i$. The excess arrival time of an image relative to an unperturbed straight path is governed by the **Fermat potential** $\phi(\boldsymbol{\theta}, \boldsymbol{\beta})$:

$$t(\boldsymbol{\theta}) = \frac{D_{\Delta t}}{c}\,\phi(\boldsymbol{\theta}, \boldsymbol{\beta}), \qquad \phi(\boldsymbol{\theta}, \boldsymbol{\beta}) = \frac{1}{2}|\boldsymbol{\theta} - \boldsymbol{\beta}|^2 - \psi(\boldsymbol{\theta})$$

where $\boldsymbol{\beta}$ is the unobservable true source position, $\psi(\boldsymbol{\theta})$ is the projected gravitational lensing potential, and $D_{\Delta t}$ is the **time-delay distance**:

$$D_{\Delta t} \equiv (1 + z_d)\frac{D_d D_s}{D_{ds}} \propto H_0^{-1}$$

Images form at stationary points of the arrival-time surface ($\nabla_{\boldsymbol{\theta}} \phi = 0$):
* **Minima (`MIN`):** Leading images (positive parity); light arrives first.
* **Saddle points (`SAD`):** Trailing images (negative parity); light arrives later.

The measurable time delay between any two images $i$ and $j$ is therefore:

$$\Delta t_{ij} = t(\boldsymbol{\theta}_j) - t(\boldsymbol{\theta}_i) = \frac{D_{\Delta t}}{c}\,\Delta\phi_{ij}$$

---

## 2. Mass Profile (`EPL + Shear`) & the Mass-Sheet Degeneracy

Early-type lensing galaxies are well modeled by an **Elliptical Power-Law (EPL)** total mass density profile $\rho(r) \propto r^{-\gamma'}$ (where $\gamma' = 2.0$ corresponds to the Singular Isothermal Ellipsoid, SIE; Kormann et al. 1994) plus a tidal **external shear** $(\gamma_{\mathrm{ext}}, \phi_{\mathrm{ext}})$ representing nearby perturbers. In `src/gravlens_rubin/lens_mass.py`, we implement the analytical hypergeometric deflection solution of Tessore & Metcalf (2015) so that $\Delta\phi_{ij}(\gamma')$ can be evaluated rapidly across a continuous grid of radial slopes $\gamma'$.

Two primary degeneracies limit single-lens $H_0$ inference:

1. **Radial Slope Degeneracy ($\gamma'$):** Steeper inner mass profiles ($\gamma' > 2$) concentrate mass closer to the center, lowering the local convergence near the Einstein ring and increasing the predicted Fermat potential difference $\Delta\phi_{ij}$ approximately as $(\gamma' - 1)$ (Kochanek 2002). Without stellar velocity dispersions or extended host-galaxy arcs, $\gamma'$ is degenerate with $H_0$.
2. **External Convergence / Mass-Sheet Degeneracy ($\kappa_{\mathrm{ext}}$):** Unmodeled mass sheets along the line of sight, such as foreground galaxy groups, rescale the inferred time-delay distance without altering image positions or flux ratios:

$$D_{\Delta t}^{\mathrm{true}} = \frac{D_{\Delta t}^{\mathrm{model}}}{1 - \kappa_{\mathrm{ext}}} \implies H_0^{\mathrm{true}} = (1 - \kappa_{\mathrm{ext}})\,H_0^{\mathrm{model}}$$

If a lens sits behind an overdense galaxy group ($\kappa_{\mathrm{ext}} > 0$) and $\kappa_{\mathrm{ext}}$ is neglected, the inferred $H_0$ is biased high. We address this directly in `src/gravlens_rubin/lens_environment.py` by measuring DESI DR10 extended-galaxy counts $N_{120}$ ($z_{\mathrm{AB}} \in [12.0, 21.5]$) within $120''$ of every lens relative to control sightlines across the Southern sky (`34` sightlines, `21,543` Tractor sources), calibrated against Millennium Simulation ray-tracing benchmarks (Rusu et al. 2017). For the diamond quad `2M1134-2103`, this method directly recovers its massive foreground group ($N_{120} = 104$, $\hat{\kappa}_{\mathrm{ext}} = +0.182 \pm 0.093$; consistent with Rusu et al. 2019).

---

## 3. Two-Image Centroid Error Propagation & HST Astrometry

For a two-image double with radial distances $r_A$ and $r_B$ from the lensing galaxy, Kochanek (2002) showed that the isothermal Fermat potential difference scales as $\Delta\phi_{AB} \approx \frac{1}{2}(r_A^2 - r_B^2)$. Because $r_A + r_B \approx \theta_{AB}$ (the image separation, known to sub-milliarcsecond precision from *Gaia*), uncertainty $\sigma_{\mathrm{cen}}$ in the lensing-galaxy centroid along the image axis propagates linearly into the Fermat potential variance:

$$\delta(\Delta\phi_{AB}) \approx \theta_{AB}\,\sigma_{\mathrm{cen}}$$

Ground-based optical cutouts with $1''$ seeing often suffer $\sigma_{\mathrm{cen}} \sim 0.05''\text{–}0.10''$, inflating the per-lens $H_0$ error budget. Space-based imaging (`src/gravlens_rubin/hst_astrometry.py`) breaks this bottleneck across our HST-imaged lenses (`0.020''–0.052''` Hubble centroids, with calibrated aperture SNRs of `+18.9` to `+32.9` including correlated empty-aperture sky variance, shot noise, and a 3% PSF-subtraction floor). Once 2-image centroid errors fall below `0.03''`, unconstrained 2D lens ellipticity and external shear become the dominant error term; `lens_mass.py` and `cosmology.py` therefore incorporate measured HST light-profile ellipticities ($q_{\mathrm{mass}} \approx 0.25 + 0.75\,q_{\mathrm{light}} \pm 0.12$, $\mathrm{PA}_{\mathrm{mass}} = \mathrm{PA}_{\mathrm{light}} \pm 18^\circ$) alongside a physically calibrated 2-image quadrupole variance floor (`12%` for HST early-type doubles, `16%` for ground-only doubles, `18%` for spiral-disk `J0504-2446`, and `0%` for 4-image quads).

---

## 4. Coupled Multi-Band Gaussian Process Time-Delay Model

In `src/gravlens_rubin/drw_model.py`, positive fluxes $F_{k,b}(t)$ of resolved lensed images $k \in \{A, B, \dots\}$ observed in photometric band $b$ at epoch $t$ are transformed to relative magnitudes $m_{k,b}(t) = -2.5\log_{10} F_{k,b}(t)$ (with $\sigma_m = (2.5/\ln 10)(\sigma_F / F)$) and modeled as:

$$m_{k,b}(t) = \mu_{k,b} + \beta_{k,b}\,t_{\mathrm{norm}} + s_b\,q(t - \Delta t_k) + \ell_k(t) + \epsilon_{k,b}(t)$$

* **$q(t)$ (Intrinsic Quasar Variability):** A shared Damped Random Walk (DRW) Gaussian process in magnitude space (log-normal in flux) with covariance $k_{\mathrm{DRW}}(\Delta t) = \sigma_{\mathrm{DRW}}^2 \exp(-|\Delta t| / \tau_{\mathrm{DRW}})$, scaled across filters by band amplitude ratios $s_b$.
* **$\ell_k(t)$ (Differential Microlensing):** An independent smooth twice-differentiable Matérn-5/2 Gaussian process per non-reference image that absorbs multiplicative stellar microlensing (additive in magnitudes) without absorbing fast intrinsic quasar flares.
* **$\mu_{k,b}, \beta_{k,b}$ (Linear Mean & Drift):** Analytically marginalized out via Restricted Maximum Likelihood (REML, including the $-\frac{1}{2}\ln|\Phi^T K^{-1}\Phi|$ Laplace determinant) with identical `microlensing_poly_order=1` in both `M1_STATIC_DRW` and `M2_MICROLENSED`, so `M1` is strictly nested inside `M2` ($\Delta k = 2$).
* **Model Selection & Uncertainties:** Coupled models are compared against an uncoupled null model ($\mathcal{H}_0$) via $\Delta\mathrm{BIC}$. Delay uncertainties use local profile-likelihood re-optimization (for doubles) and full joint-Hessian inversion (exporting the $(N-1)\times(N-1)$ delay covariance $\boldsymbol{\Sigma}_{\Delta t}$ for quads).

---

## 5. Differential Chromatic Refraction (DCR) in Rubin Alerts

For compact lenses ($\theta_{AB} \lesssim 1''$) observed from the ground in Rubin LSST `u` and `g` bands, atmospheric refraction shifts the apparent centroid of a blue, emission-line quasar toward the zenith along the parallactic angle as a function of airmass $\tan(z)$ (Temple & Lister 2026). Because this chromatic shift could mimic a variability-induced centroid wobble along the A–B image axis, `src/gravlens_rubin/astrometry.py` projects the Rubin alert astrometric residuals onto both the A–B separation vector and the local parallactic angle to isolate true flux-ratio variability from atmospheric DCR.

---

## 6. Red-Sequence Deflector Photo-$z_d$ & Hierarchical $H_0$ Inference

Lensing galaxies are predominantly massive, passive early-type galaxies that lie tightly on the optical/near-infrared red sequence. When a spectroscopic deflector redshift is unavailable, `src/gravlens_rubin/lens_photoz.py` estimates $z_d$ from DECam `griz` + `unWISE` `W1` colors calibrated against DESI spectroscopic Luminous Red Galaxies (Zhou et al. 2021) and propagates $\sigma_{z_d}$ directly into $D_{\Delta t}(z_d, z_s)$.

Finally, `src/gravlens_rubin/cosmology.py` combines the clean lenses passing $|\Delta t|/\sigma_{\Delta t} \ge 3.0$ (propagating the full $3\times 3$ quad delay covariance via Sherman–Morrison–Woodbury and excluding regularization priors from the $\gamma'$ likelihood) into a two-tier hierarchical Bayesian posterior over $(H_0, \mu_{\gamma'})$ following the TDCOSMO IV framework (Birrer et al. 2020):

$$p(H_0, \mu_{\gamma'} \mid \{\Delta t_k\}) \propto p(H_0)\,p(\mu_{\gamma'})\,\prod_{k=1}^{N_{\mathrm{lens}}} \int p(\Delta t_k \mid H_0, \gamma'_k, \kappa_{\mathrm{ext}, k}, z_{d,k})\,p(\gamma'_k \mid \mu_{\gamma'})\,p(\kappa_{\mathrm{ext}, k})\,p(z_{d,k})\,\mathrm{d}\gamma'_k\,\mathrm{d}\kappa_{\mathrm{ext}, k}\,\mathrm{d}z_{d,k}$$

Under a SLACS-motivated population prior on the mean radial slope $\mu_{\gamma'} \sim \mathcal{N}(2.02, 0.06^2)$, the remediated Southern sample yields $H_0 = 37.6^{+7.1}_{-6.2}\text{ km s}^{-1}\text{ Mpc}^{-1}$ ($\mu_{\gamma'} = 2.02 \pm 0.06$) for the spectroscopic-$z_d$ Gold Tier ($N = 2$) and:

$$H_0 = 43.4^{+7.9}_{-8.3}\text{ km s}^{-1}\text{ Mpc}^{-1}, \qquad \mu_{\gamma'} = 2.00 \pm 0.06$$

for the full 6-lens (8-delay) clean sample (`3.04σ` from Planck 2018 and `3.73σ` from SH0ES; unchanged to `<0.1` $\text{km s}^{-1}\text{ Mpc}^{-1}$ under Planck $\Omega_m \sim \mathcal{N}(0.315, 0.007^2)$), while `J0504-2446` ($71.1^{+26.9}_{-30.0}$), `J1206-2543` ($70.3^{+32.0}_{-24.7}$), and 4-image quad `2M1134-2103` ($88.2^{+27.6}_{-25.8}$) individually agree with concordance cosmology.

---

## Related Documentation

* [Project Overview (README)](../README.md)
* [Problem Statement & Literature Review](PROBLEM_AND_LITERATURE.md)
* [Engineering & Pipeline Approach](APPROACH.md)
* [Complete Experimental Results (Sections 1–15)](RESULTS.md)
* [Unconfirmed Follow-Up Dossiers (#1–#13)](FOLLOWUP_DOSSIERS.md)
* [Acronyms & Glossary](acronyms.md)
* [Research Note (PDF)](../paper/main.pdf) | [LaTeX Source](../paper/main.tex)
