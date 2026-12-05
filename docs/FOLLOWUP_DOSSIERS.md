# Gaia DR4 `GravLens` × Vera C. Rubin Observatory — Spectroscopic & Imaging Follow-Up Dossiers

Generated via `uv run gravlens-rubin build-dossiers` (multimodal Interactions API over WCS-aligned Rubin Science/Template/Difference cutouts + Gaia DR4 multiplet astrometry/photometry + calibrated `gemini-decision-1` & `gemini-embedding-2` telemetry), and augmented with our **Immediate Physics Check** (`gaiadr4.grav_lens_observation` 2014–2020 space-resolved variability + DESI Legacy Survey DR10 Tractor/WISE/residual deflector audit).

### Pre-Spectroscopy Physics Audit & Updated Observing Priority

| Updated Rank | Candidate (`lens_source_id`) | $\theta_{AB}$ | $\mathrm{PA}_{AB}$ | $(W1-W2)_{\mathrm{Vega}}$ | DR10 Morphology & Colors | Physics Audit Disposition |
|---|---|---:|---:|---:|---|---|
| **Tier 1 — #1** | `DR4Gaia210231.676-211944.60` (`6808927760200769792`) | $2.11''$ | $221.7^\circ$ | **`+1.21`** | `PSF + PSF`, $\Delta i = 0.04$, $\Delta z = 0.03$, $z_{\mathrm{qsoc}} = 1.482$ | **Validated Tier-1 WISE AGN Pair** |
| **Tier 1 — #2** | `DR4Gaia223151.251-031646.56` (`2628119591123584000`) | $1.40''$ | $268.1^\circ$ | `+0.41` ($z=3.2$) | `PSF + PSF`, $\Delta(g-r) = 0.06$, **`+3.1σ` inter-image red residual** | **Upgraded Tier-1 High-$z$ Lens Lead** |
| **Tier 1 — #3** | `DR4Gaia211330.323-225259.06` (`6804647632016468352`) | $0.86''$ | $241.2^\circ$ | **`+1.42`** | `PSF + PSF`, $\Delta(g-i) = 0.25$, Gaia `minvar = 0.098`, `dlogvar = 0.11` | **Upgraded Tier-1 Sub-Arcsec WISE AGN Pair** |
| **Tier 1 — #4** | `DR4Gaia205654.758-142725.22` (`6886790569474006144`) | $1.64''$ | $173.3^\circ$ | **`+1.10`** | `PSF + PSF`, $r = 18.10 / 18.30$, $\Delta(g-r) = 0.22$, `4.7σ` peak arc residual | **Validated Bright ($G=18.3$) WISE AGN Pair** |
| **Tier 1 — #5** | `DR4Gaia203520.746-123039.72` (`6900033534198022912`) | $2.14''$ | $310.5^\circ$ | **`+1.10`** | `PSF + PSF`, blue $g-i = 0.27 / 0.85$, opposite-sign Rubin dual flicker | **Validated Tier-1 WISE AGN Pair** |
| **Tier 2 — Caution** | `DR4Gaia210419.549-211950.66` (`6808273001025663488`) | $1.41''$ | $143.7^\circ$ | **`+1.15`** | `PSF + PSF`, strongly chromatic ($\Delta(g-z) = 1.96$), `dlogvar = 0.73` | **Reddened/Deflector-Blended vs. M-Dwarf Companion** |
| **Demoted** | `DR4Gaia004422.166-444835.14` (`4979532551238571136`) | $2.07''$ | $144.2^\circ$ | `+0.57` | **`REX + SER`** ($r_B = 18.55$, $r_{\mathrm{eff}} = 0.73''$ Sérsic galaxy) | **Demoted — QSO + Early-Type Galaxy Projection** |

---

## 1. DR4Gaia210231.676-211944.60 (`6808927760200769792`) — Cohort 3A #1 Lead

### 1. Multiplet Geometry & Color Hygiene
* **Separation & Astrometry:** 2-component Gaia DR4 system (`DR4Gaia210231.676-211944.60`) with $\Delta\theta = 2.114''$ at position angle $\mathrm{PA}_{AB} = 221.67^\circ$ (`n_obs = 33 / 25`).
* **Photometry:** Component A ($G = 20.45$) and B ($G = 20.63$) exhibit a clean flux ratio $f_B/f_A = 0.85$.
* **Color Hygiene:** Highly consistent BP/RP colors ($\Delta_{\mathrm{BP/RP}} = 0.101$ asinh, `is_color_consistent: true`, Wasserstein distance $0.07$).
* **Redshift:** QSOC spectroscopic/photometric redshift locked at $z_{\mathrm{qsoc}} = 1.4818$.

### 2. Rubin Cutout & Multimodal Triage
* **Morphology:** Science/Template cutouts display two well-resolved point sources. Difference frames across two camera rotations (`ROTPA 34°, 54°`) show clean dual-component positive residuals on both A and B without dipole artifacts (`dipole_fraction: 0.0`, SNR $23\text{–}25$).
* **Crosshair & Classification:** `off_center_lensed_flicker` ($p = 0.679$ on epoch 1; `priority_score = 1.51 / 1.77`), passing the calibrated 0%-FPR strong-lens cut.
* **Benchmarks:** Highest confirmed-lens embedding similarity in the project (`max_benchmark_cos_sim: 0.9584`).

### 3. Variability & Time-Delay Outlook
* **Rubin Baseline:** $133.7$-day baseline across $i, z$ bands with $6$ zero-dipole alert epochs.
* **Delay Scale:** Given $\Delta\theta \approx 2.11''$ at $z = 1.48$, the expected macro-image time delay is $\Delta t \approx 40\text{–}90\text{ days}$.
* **DRW Status:** Currently `awaiting_seasonal_epochs` ($\ge 12$ nightly epochs with $\ge 30\text{ d}$ dual-component forced-photometry overlap).

### 4. Recommended Follow-Up Plan
* **Spectroscopy:** Align a long-slit spectrograph at $\mathrm{PA} = 221.7^\circ$ to capture both images simultaneously; confirm identical redshift and lensing parity via broad emission line profiles (C IV $\lambda 1549$, C III] $\lambda 1909$, Mg II $\lambda 2799$) and search for intervening deflector absorption.
* **High-Resolution Imaging:** Trigger AO or HST/JWST near-IR imaging to isolate the deflector galaxy between A and B.
* **Photometry Cadence:** Monitor Rubin $i/z$ forced photometry every $3\text{–}4$ days across Year 1–2.

### 5. Immediate Physics Check (Gaia DR4 Epochs + Legacy DR10)
* **Legacy DR10 & WISE:** Confirmed `CLEAN_ACHROMATIC_WISE_AGN_PAIR` (`PSF + PSF`, strong mid-IR AGN excess $(W1 - W2)_{\mathrm{Vega}} = +1.21\text{ mag}$, nearly identical red magnitudes $i_A = 20.29, i_B = 20.25$ and $z_A = 20.19, z_B = 20.16$; peak red residual $4.0\sigma$).
* **Gaia 2014–2020 Transits:** `25` and `20` binned epochs (`minvar = 0.045`, `dlogvar = 0.210`); modest 4.5% optical modulation during 2014–2020 leaves $\Delta t$ unconstrained in Gaia alone ($\Delta\mathrm{BIC} = -3.09$), making multi-band Rubin forced photometry decisive.
* **Joint 12-Year Gaia + Rubin Fit (`fit-joint-12yr`):** Assembled a **12.1-year** (`2014–2026`, $N = 50$) multi-band light curve combining `45` Gaia `G` epochs with `5` initial Rubin `i, z` epochs on Component A; selects `M1_STATIC_DRW` ($\Delta\mathrm{BIC} = -3.51$, zero false delay prior to Component B forced-photometry coverage).

---

## 2. DR4Gaia210419.549-211950.66 (`6808273001025663488`) — Cohort 3A `ACCEPT_HIGH_PRIORITY`

### 1. Multiplet Geometry & Color Hygiene
* **Separation & Astrometry:** $\Delta\theta = 1.408''$ at position angle $\mathrm{PA}_{AB} = 143.7^\circ$ (`n_obs = 52 / 50`, HESIOD `0.815`).
* **Photometry & Color:** Component A ($G = 19.38$) and Component B ($G = 19.80$), flux ratio $f_B/f_A = 0.676$, BP/RP color consistency passes ($\Delta_{\mathrm{asinh}} = 0.404$). Source redshift is currently unconstrained.

### 2. Rubin Cutout & Multimodal Triage
* **Disposition:** Live `gemini-decision-1` assigns **`ACCEPT_HIGH_PRIORITY`** (`priority_score = 2.39`), classifying morphology as `off_center_lensed_flicker` ($p = 0.742$) with strong Gaia crosshair alignment ($p = 0.867$), low artifact risk ($p = 0.296$, `dipole_fraction = 0.0`), and high benchmark similarity ($\cos\theta = 0.9434$). Science and Difference cutouts (`ROTPA 50°`, SNR $21.7$) reveal clean dual residuals on both A and B.

### 3. Variability & Time-Delay Outlook
* **Baseline & Scale:** Single initial `i`-band alert epoch; at $\Delta\theta = 1.41''$, the expected cosmological time delay is $\Delta t \approx 25\text{–}65\text{ days}$ (`awaiting_seasonal_epochs`).

### 4. Recommended Follow-Up Plan
* **Spectroscopy:** Long-slit optical spectroscopy at $\mathrm{PA} = 143.7^\circ$ targeting C IV $\lambda 1549$, C III] $\lambda 1909$, and Mg II $\lambda 2799$.
* **Imaging & Monitoring:** AO / space-based NIR imaging for deflector detection; multi-band Rubin $g, r, i$ forced photometry.

### 5. Immediate Physics Check (Gaia DR4 Epochs + Legacy DR10)
* **Chromatic Caution (`Tier 2`):** While WISE confirms a luminous mid-IR AGN ($(W1 - W2)_{\mathrm{Vega}} = +1.15\text{ mag}$), Legacy DR10 reveals a sharp optical color split between blue Component A ($g = 19.44, i = 19.29, z = 19.52$; $g - z = -0.08$) and red Component B ($g = 20.76, i = 19.10, z = 18.88$; $g - z = +1.88$, $\Delta(g - z) = 1.96\text{ mag}$) alongside discordant Gaia variance (`dlogvar = 0.725`). Long-slit spectroscopy along $\mathrm{PA} = 143.7^\circ$ is needed to test a heavily dust-reddened / lens-blended counter-image against a projected M-dwarf companion.

---

## 3. DR4Gaia205654.758-142725.22 (`6886790569474006144`) — Cohort 4A #1 Lead

### 1. Multiplet Geometry & Color Hygiene
* **Separation & PA:** $\Delta\theta = 1.643''$, position angle $\mathrm{PA}_{AB} = 173.3^\circ$ (`n_obs = 51 / 50`, HESIOD `0.685`).
* **Photometry:** Nearly equal-brightness pair: Component A ($G = 18.33$ mag) and Component B ($G = 18.55$ mag), flux ratio $f_B/f_A = 0.814$. Quasar redshift ($z_{\mathrm{qsoc}}$) awaits spectroscopic measurement.

### 2. Rubin Cutout & Multimodal Triage
* **Morphology:** Live $i$-band cutouts (`ROTPA 44°`) show two crisp resolved point sources dead-center on Gaia A and B with clean positive brightening on A (`off_center_lensed_flicker` $p = 0.681$, `p_aligned = 0.570`, `p_artifact = 0.349`, `priority_score = 1.820`, `max_benchmark_cos_sim = 0.9325`, `dipole_fraction = 0.0`). Passes the calibrated 0%-FPR lens cut.

### 3. Variability & Time-Delay Outlook
* **Delay Scale:** Bright ($G \approx 18.3\text{–}18.5$) $1.64''$ pair with anticipated cosmological delay $\Delta t \approx 30\text{–}80\text{ days}$ (`awaiting_seasonal_epochs`).

### 4. Recommended Follow-Up Plan
* **Spectroscopy:** Rapid 2m–4m optical long-slit spectroscopy at $\mathrm{PA} = 173.3^\circ$ (bright enough at $G = 18.3$ for short exposure confirmation of Mg II / C III] / C IV).
* **Imaging & Cadence:** High-resolution NIR imaging for the lensing galaxy and 3–4 day Rubin $griz$ forced photometry.

### 5. Immediate Physics Check (Gaia DR4 Epochs + Legacy DR10)
* **Legacy DR10 & WISE:** Confirmed `CLEAN_ACHROMATIC_WISE_AGN_PAIR` (`PSF + PSF`, $r_A = 18.10, r_B = 18.30$, $\Delta(g - r) = 0.22\text{ mag}$, strong WISE AGN excess $(W1 - W2)_{\mathrm{Vega}} = +1.10\text{ mag}$ ruling out a foreground stellar binary, plus a $4.7\sigma$ peak eastern residual feature). Optically quiet during Gaia 2014–2020 (`minvar = 0.012`) before brightening in 2026 Rubin `i`-band alerts.

---

## 4. DR4Gaia203520.746-123039.72 (`6900033534198022912`) — Cohort 4A Anti-Correlated Dual Flicker

### 1. Multiplet Geometry & Color Hygiene
* **Separation & PA:** $\Delta\theta = 2.138''$ at $\mathrm{PA}_{AB} = 310.5^\circ$ (`n_obs = 51 / 47`, HESIOD `0.638`).
* **Photometry & Color:** Nearly equal magnitudes $G_A = 19.94$, $G_B = 20.08$ ($f_B/f_A = 0.87$), color-consistent ($\Delta_{\mathrm{BP/RP}} = 0.610$).

### 2. Rubin Cutout & Multimodal Triage
* **Opposite-Sign Lensed Image Residuals:** Rubin $r$-band cutout (`ROTPA 144°`) displays two crisp resolved point sources where Component A faded (clean circular negative monopole) while Component B brightened ($2.14''$ away). Because Rubin's single-source alert pipeline flagged `isDipole = True` across the opposite-sign pair, `p_subtraction_artifact` rose to $0.76$, yet `gemini-decision-1` scored **`off_center_lensed_flicker = 0.862`** (`p_aligned = 0.622`, `priority = 1.63`, `max_benchmark_cos_sim = 0.9419`).

### 3. Variability & Time-Delay Outlook
* **Delay Scale:** At $\Delta\theta = 2.14''$, opposite-sign variability between A and B is a classic signature of intrinsic quasar turnover across a $\Delta t \sim 40\text{–}90\text{ day}$ cosmological lag.

### 4. Recommended Follow-Up Plan
* **Spectroscopy:** Long-slit spectroscopy along $\mathrm{PA} = 310.5^\circ$ to verify identical quasar spectra on A and B.
* **Pipeline Note:** Demonstrates why wide ($1.5''\text{–}2.5''$) opposite-sign dual-component residuals should inspect per-component monopolarity rather than relying solely on catalog-level `isDipole`.

### 5. Immediate Physics Check (Gaia DR4 Epochs + Legacy DR10)
* **Legacy DR10 & WISE:** Confirmed `CLEAN_ACHROMATIC_WISE_AGN_PAIR` (`PSF + PSF`, blue optical point sources $g_A = 20.13, i_A = 19.86$ and $g_B = 20.48, i_B = 19.63$ with strong WISE AGN excess $(W1 - W2)_{\mathrm{Vega}} = +1.10\text{ mag}$). Gaia 2014–2020 epochs (`30 / 29` binned transits) show gentle monotonic fading on A (`minvar = 0.036`) with a shallow positive $\Delta\ln\mathcal{L} = +1.19$ bump near $\Delta t_{AB} \approx +156 \pm 31\text{ d}$ ($\Delta\mathrm{BIC} = -1.70$).

---

## 5. DR4Gaia211330.323-225259.06 (`6804647632016468352`) — Cohort 3A Ultra-Compact Pair

### 1. Multiplet Geometry & Color Hygiene
* **Separation & PA:** $\Delta\theta = 0.860''$ at $\mathrm{PA}_{AB} = 241.17^\circ$ (`n_obs = 51 / 22`, HESIOD `0.774`; spurious `n_obs = 4` transit split pruned). $G_A = 19.00$, $G_B = 20.63$ ($f_B/f_A = 0.22$).

### 2. Rubin Cutout & Multimodal Triage
* **Morphology:** Compact point-like profile (`extendedness = 0.014`) with clean zero-dipole $i/z$ brightening over $123.7$ days (`off_center_lensed_flicker` $p = 0.518$, `priority = 1.56`, `max_benchmark_cos_sim = 0.9557`).

### 3. Variability & Time-Delay Outlook
* **Delay Scale:** Sub-arcsecond $0.86''$ geometry predicts a fast $\Delta t \sim 5\text{–}25\text{ day}$ delay ideal for `blended_echo` DRW extraction once $>15$ nightly epochs accumulate.

### 4. Recommended Follow-Up Plan
* **Spectroscopy & AO:** Good-seeing ($\le 0.7''$) or AO-fed spectroscopy along $\mathrm{PA} = 241.2^\circ$ plus HST/Euclid/JWST imaging.

### 5. Immediate Physics Check (Gaia DR4 Epochs + Legacy DR10)
* **Upgraded to Tier 1 — #3:** Legacy DR10 confirms `CLEAN_ACHROMATIC_WISE_AGN_PAIR` (`PSF + PSF`, $\Delta(g - i) = 0.25\text{ mag}$) with the **strongest WISE AGN dust excess in the entire 15-target sample** ($(W1 - W2)_{\mathrm{Vega}} = +1.42\text{ mag}$), and Gaia 2014–2020 transits show active, closely matched $\sim 10\%$ fractional variability across both components (`minvar = 0.098`, `dlogvar = 0.111`). Joint **12.1-year** Gaia `G` + Rubin `i` light curve ($N = 42$) assembled (`fit-joint-12yr`).

---

## 6. DR4Gaia223151.251-031646.56 (`2628119591123584000`) — Cohort 3A High-Redshift ($z = 3.20$) Pair

### 1. Multiplet Geometry & Color Hygiene
* **Separation & Redshift:** $\Delta\theta = 1.398''$ at $\mathrm{PA}_{AB} = 268.1^\circ$ (`n_obs = 68 / 36`), $G_A = 19.77$, $G_B = 20.58$ ($f_B/f_A = 0.473$), $\Delta_{\mathrm{BP/RP}} = 0.241$, **$z_{\mathrm{qsoc}} = 3.1985$**.

### 2. Rubin Cutout & Multimodal Triage
* **Morphology:** $7$ zero-dipole $i$-band alerts spanning $141.6$ days (`ROTPA 88°`), clean positive monopole on A (`off_center_lensed_flicker` $p = 0.436$, `priority = 1.35`, `max_benchmark_cos_sim = 0.9498`).

### 3. Variability & Time-Delay Outlook
* **Delay Scale:** High-$z$ ($1+z_s = 4.20$) time dilation stretches observer-frame $\tau_{\mathrm{DRW}}$ and yields $\Delta t \sim 30\text{–}70\text{ days}$.

### 4. Recommended Follow-Up Plan
* **Spectroscopy:** Optical long-slit along $\mathrm{PA} = 268.1^\circ$ targeting bright optical Ly$\alpha$ $\lambda 1216$ (at $5105\text{ \AA}$) and C IV $\lambda 1549$ (at $6503\text{ \AA}$).

### 5. Immediate Physics Check (Gaia DR4 Epochs + Legacy DR10)
* **Upgraded to Tier 1 — #2:** Legacy DR10 classifies this $z_{\mathrm{qsoc}} = 3.198$ pair as `ACHROMATIC_HIGHZ_QSO_PAIR_WITH_RESIDUAL` (`PSF + PSF` with virtually identical colors $\Delta(g - r) = 0.057\text{ mag}$ and $\Delta(g - z) = 0.102\text{ mag}$, expected $z = 3.2$ $(W1 - W2)_{\mathrm{Vega}} = +0.41$, matched Gaia variability `dlogvar = 0.089`, and a **`+3.12σ` positive red inter-image deflector residual** between A and B). Joint **12.0-year** Gaia `G` + Rubin `i` baseline ($N = 54$) is assembled and ready for Year-1 Component B forced photometry ($\Delta\mathrm{BIC} = -3.17$).

---

## 7. DR4Gaia004422.166-444835.14 (`4979532551238571136`) — Cohort 4A ELAIS-S1 DDF Pair

### 1. Multiplet Geometry & Color Hygiene
* **Separation & PA:** $\Delta\theta = 2.070''$ at $\mathrm{PA}_{AB} = 144.2^\circ$ (`n_obs = 50 / 74`, transit split `comp 3` pruned), $G_A = 20.78$, $G_B = 21.06$ ($f_B/f_A = 0.774$), $\Delta_{\mathrm{BP/RP}} = 0.322$.

### 2. Rubin Cutout & Multimodal Triage
* **Morphology:** Situated inside the high-cadence **ELAIS-S1 Deep Drilling Field** (`4` $g$-band alerts over $36.0$ days, `ROTPA 13°`); clean negative fading on A (`off_center_lensed_flicker` $p = 0.571$, `priority = 1.53`, passes 0%-FPR lens cut).

### 3. Variability & Time-Delay Outlook
* **DDF Advantage:** Inside ELAIS-S1, Rubin's dense multi-band DDF cadence will rapidly build $>100$ forced-photometry epochs across A and B ($\Delta t \sim 30\text{–}90\text{ days}$).

### 4. Recommended Follow-Up Plan
* **Spectroscopy & Archival Check:** Long-slit spectroscopy along $\mathrm{PA} = 144.2^\circ$ and immediate cross-check against archival DES / Voice / Euclid ELAIS-S1 deep stacks for the intervening lens galaxy.

### 5. Immediate Physics Check — **DEMOTED (`QSO_GALAXY_PAIR_PROJECTION`)**
* **Contaminant / Projection Identified Prior to Spectroscopy:** Legacy DR10 Tractor resolves Component A (`REX`, $g = 20.72, r = 20.38, g - r = 0.34$) as a compact blue AGN projected $2.07''$ NW of the center of a bright extended early-type Sérsic galaxy (`B`, `SER`, $r_{\mathrm{eff}} = 0.73''$, $r = 18.55, z = 17.94, g - r = 0.93$). Gaia's narrow PSF window isolated the galaxy's core at $G_B = 21.06$. Demoted from two-image quasar spectroscopy unless deep Euclid / Rubin DDF stacks reveal a faint third counter-image SE of galaxy B.
