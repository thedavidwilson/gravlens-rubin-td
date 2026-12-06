# Astrophysics & Statistical Methodology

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

If a lens sits behind an overdense galaxy group ($\kappa_{\mathrm{ext}} > 0$) and $\kappa_{\mathrm{ext}}$ is neglected, the inferred $H_0$ is biased high. We address this directly in `src/gravlens_rubin/lens_environment.py` by measuring DESI DR10 galaxy number counts $N_{120}$ within $120''$ of every lens relative to control sightlines across the Southern sky (`33` sightlines, `20,750` Tractor sources). For the diamond quad `2M1134-2103`, this method directly recovers its massive foreground group ($N_{120} = 105$, $\hat{\kappa}_{\mathrm{ext}} = +0.241 \pm 0.106$; consistent with Rusu et al. 2019).

---

## 3. Two-Image Centroid Error Propagation & HST Astrometry

For a two-image double with radial distances $r_A$ and $r_B$ from the lensing galaxy, Kochanek (2002) showed that the isothermal Fermat potential difference scales as $\Delta\phi_{AB} \approx \frac{1}{2}(r_A^2 - r_B^2)$. Because $r_A + r_B \approx \theta_{AB}$ (the image separation, known to sub-milliarcsecond precision from *Gaia*), uncertainty $\sigma_{\mathrm{cen}}$ in the lensing-galaxy centroid along the image axis propagates linearly into the Fermat potential variance:

$$\delta(\Delta\phi_{AB}) \approx \theta_{AB}\,\sigma_{\mathrm{cen}}$$

Ground-based optical cutouts with $1''$ seeing often suffer $\sigma_{\mathrm{cen}} \sim 0.05''\text{–}0.10''$, inflating the per-lens $H_0$ error budget. Space-based imaging breaks this bottleneck across `8` of our `11` active lenses (`0.020''–0.052''` Hubble centroids, including `+83.7σ` in `PS J2244-0550` and `+230.8σ` in newly confirmed `Dossier #11`). Once 2-image centroid errors fall below `0.03''`, unconstrained 2D lens ellipticity and external shear become the dominant error term; `lens_mass.py` and `cosmology.py` therefore incorporate measured HST light-profile ellipticities ($q_{\mathrm{mass}} \approx 0.25 + 0.75\,q_{\mathrm{light}} \pm 0.12$, $\mathrm{PA}_{\mathrm{mass}} = \mathrm{PA}_{\mathrm{light}} \pm 18^\circ$) alongside a physically calibrated 2-image quadrupole variance floor (`12%` for HST early-type doubles, `16%` for ground-only doubles, `18%` for spiral-disk `J0504-2446`, and `0%` for 4-image quads).

---

## 4. Coupled Multi-Band Gaussian Process Time-Delay Model

In `src/gravlens_rubin/drw_model.py`, each lensed image $k \in \{A, B, \dots\}$ observed in photometric band $b$ at epoch $t$ is modeled as:

$$m_{k,b}(t) = \mu_{k,b} + s_b\,q(t - \Delta t_k) + \ell_k(t) + \epsilon_{k,b}(t)$$

* **$q(t)$ (Intrinsic Quasar Variability):** A shared Damped Random Walk (DRW) Gaussian process with covariance $k_{\mathrm{DRW}}(\Delta t) = \sigma_{\mathrm{DRW}}^2 \exp(-|\Delta t| / \tau_{\mathrm{DRW}})$, scaled across filters by band amplitude ratios $s_b$.
* **$\ell_k(t)$ (Differential Microlensing):** An independent smooth Matérn-5/2 Gaussian process per image that absorbs uncorrelated stellar microlensing variations in the lensing galaxy without absorbing fast intrinsic quasar flares.
* **$\mu_{k,b}$ (Mean Flux Offsets):** Analytically marginalized out of the Gaussian likelihood via a rank-1 Sherman–Morrison update (or block-mean marginalization), eliminating nuisance parameters from the nonlinear optimization.
* **Model Selection (`M1` vs. `M2`):** Comparing the coupled time-delay model (`M2`) against an uncoupled or zero-delay null model (`M1`) via $\Delta\mathrm{BIC}$ separates true delayed echoes from noise or pure microlensing.

---

## 5. Differential Chromatic Refraction (DCR) in Rubin Alerts

For compact lenses ($\theta_{AB} \lesssim 1''$) observed from the ground in Rubin LSST `u` and `g` bands, atmospheric refraction shifts the apparent centroid of a blue, emission-line quasar toward the zenith along the parallactic angle as a function of airmass $\tan(z)$ (Temple & Lister 2026). Because this chromatic shift could mimic a variability-induced centroid wobble along the A–B image axis, `src/gravlens_rubin/astrometry.py` projects the Rubin alert astrometric residuals onto both the A–B separation vector and the local parallactic angle to isolate true flux-ratio variability from atmospheric DCR.

---

## 6. Red-Sequence Deflector Photo-$z_d$ & Hierarchical $H_0$ Inference

Lensing galaxies are predominantly massive, passive early-type galaxies that lie tightly on the optical/near-infrared red sequence. When a spectroscopic deflector redshift is unavailable, `src/gravlens_rubin/lens_photoz.py` estimates $z_d$ from DECam `griz` + `unWISE` `W1` colors calibrated against DESI spectroscopic Luminous Red Galaxies (Zhou et al. 2021) and propagates $\sigma_{z_d}$ directly into $D_{\Delta t}(z_d, z_s)$.

Finally, `src/gravlens_rubin/cosmology.py` combines all 11 active lenses (13 independent time delays, including the three delays of quad `2M1134-2103`) into a joint hierarchical Bayesian posterior over $(H_0, \mu_{\gamma'})$ following the TDCOSMO IV framework (Birrer et al. 2020):

$$p(H_0, \mu_{\gamma'} \mid \{\Delta t_k\}) \propto p(H_0)\,p(\mu_{\gamma'})\,\prod_{k=1}^{N_{\mathrm{lens}}} \int p(\Delta t_k \mid H_0, \gamma'_k, \kappa_{\mathrm{ext}, k}, z_{d,k})\,p(\gamma'_k \mid \mu_{\gamma'})\,p(\kappa_{\mathrm{ext}, k})\,p(z_{d,k})\,\mathrm{d}\gamma'_k\,\mathrm{d}\kappa_{\mathrm{ext}, k}\,\mathrm{d}z_{d,k}$$

Under a SLACS-motivated population prior on the mean radial slope $\mu_{\gamma'}$, the 11-lens Southern sample yields:

$$H_0 = 59.3^{+9.4}_{-8.3}\text{ km s}^{-1}\text{ Mpc}^{-1}, \qquad \mu_{\gamma'} = 1.97 \pm 0.06$$

which lies within `0.86σ` of Planck 2018 ($67.4 \pm 0.5$) and `1.45σ` of SH0ES ($73.04 \pm 1.04$), establishing a clean, bias-controlled baseline that will tighten rapidly as Rubin Year-1 multi-band alerts accumulate across the 35-target watchlist.

---

## Related Documentation

* [Project Overview (README)](../README.md)
* [Problem Statement & Literature Review](PROBLEM_AND_LITERATURE.md)
* [Engineering & Pipeline Approach](APPROACH.md)
* [Complete Experimental Results (Sections 1–12)](RESULTS.md)
* [Unconfirmed Follow-Up Dossiers (#1–#13)](FOLLOWUP_DOSSIERS.md)
* [Research Note (PDF)](../paper/main.pdf) | [LaTeX Source](../paper/main.tex)
