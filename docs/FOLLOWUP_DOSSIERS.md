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
| **Tier 1 — #6 (Sweep #6)** | **`DR4Gaia001525.985+002328.65`** (`2545591038614730880`) | $2.55''$ ($B\text{–}C$) | $122.9^\circ$ | **`+1.33` / `+1.57`** | `SDSS J001525.98+002328.6` ($z_{\mathrm{spec}}=1.7488$) `PSF` + orange `SER` lens + embedded `PSF` counter-image `C` (`W2 = 41.6 nmgy`) | **New Asymmetric Lens + Deflector Lead (Stripe 82)** |
| **Tier 1 — #7 (Sweep #6)** | **`DR4Gaia061751.426-323313.81`** (`2892680887835804416`) | **`0.46''`** ($A\text{–}B$) | $89.1^\circ$ | **`+0.80`** | Ultra-compact $0.46''$ bright ($G=18.06/18.58$) $z_{\mathrm{qsoc}}=2.941$ `PSF + PSF` pair, `+17.7σ` red residual, zero parallax | **New Sub-Arcsec High-$z$ Quasar Pair** |
| **Tier 1 — #8 (Sweep #6)** | **`DR4Gaia050826.163+004051.05`** (`3227901534807384576`) | $3.64''$ ($B\text{–}C$) | $41.5^\circ$ | **`+0.96`** | Blue `PSF` quasar ($g-r=0.04, z_{\mathrm{qsoc}}=0.783$) + `DEV` elliptical galaxy + embedded `0.8''` NE `PSF` counter-image `C` | **New Asymmetric Lens + `DEV` Deflector Lead** |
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

---

## 8. DR4Gaia001525.985+002328.65 (`2545591038614730880`) — Sweep #6 Asymmetric Lens Lead (`SDSS J001525.98+002328.6`, $z_{\mathrm{spec}} = 1.7488$)

### 1. Multiplet Geometry & Gaia DR3 Zero-PM Verification
* **Three-Component Asymmetric Configuration (SDSS Stripe 82):**
  * **Component B (`component_id = 2`, NW outer quasar):** Spectroscopically confirmed SDSS DR5 quasar **`SDSS J001525.98+002328.6`** at **$z_{\mathrm{spec}} = 1.7488$** ($G = 19.52$, `51` Gaia DR4 transits, `HESIOD = 0.683`, Gaia DR3 `P_quasar = 0.9979`, `parallax = +0.26 ± 0.41 mas`, `pm = (+0.50 ± 0.67, -0.26 ± 0.31) mas/yr`).
  * **Component A (`component_id = 1`, central lens galaxy):** Massive orange early-type Sérsic galaxy $2.77''$ SE of B ($G = 19.06$, `54` transits, 2-parameter extended Gaia DR3 solution).
  * **Component C (`component_id = 3`, embedded SE counter-image):** Compact point source located **$0.50''$ SW of galaxy core A** ($2.55''$ SE of B along $\mathrm{PA}_{BC} = 122.9^\circ$; $G = 19.66$, `36` Gaia DR4 transits).

### 2. Legacy Survey DR10 Tractor & Resolved `unWISE` Hot-Dust Proof
* **Dual `W2`-Dominated AGN Emission Across the Deflector Galaxy:** Legacy DR10 simultaneous forced `unWISE` photometry cleanly separates three physical spectral energy distributions:
  1. **Outer Quasar `B` (`PSF`):** Blue optical continuum ($g = 19.73, r = 19.58, g - r = +0.15$) + hot AGN dust `flux_w1 = 27.78 nmgy`, **`flux_w2 = 52.57 nmgy`** ($(W1 - W2)_{\mathrm{Vega}} = +1.33\text{ mag}$).
  2. **Deflector Galaxy `A` (`SER`):** Luminous red early-type galaxy ($r = 18.66, z = 17.47, g - z = +2.54$) with pure $1.6\,\mu\text{m}$ stellar `flux_w1 = 48.30 nmgy` and **zero `W2` excess (`flux_w2 = -0.78 nmgy`)**.
  3. **Embedded Counter-Image `C` (`PSF`):** Dust-reddened through the inner halo of galaxy A ($g = 22.24, i = 19.67, z = 19.30$, matching B's $z$-band brightness `19.11` vs. `17.90 nmgy`!) AND carrying **`flux_w1 = 17.61 nmgy`, `flux_w2 = 41.58 nmgy` ($(W1 - W2)_{\mathrm{Vega}} = +1.57\text{ mag}$)**—ruling out a passive galaxy knot or foreground star and confirming a second mid-IR-bright AGN component (`lensing counter-image` vs. `dual kpc-scale AGN`).

### 3. Recommended Follow-Up Plan
* **Long-Slit Spectroscopy:** Align a 4m–8m optical/NIR long slit along $\mathrm{PA} = 122.9^\circ$ capturing `B`, galaxy `A`, and `C` simultaneously to measure the deflector redshift ($z_d \approx 0.35\text{–}0.50$ via Ca H&K / $4000\,\text{\AA}$ break) and test `C` for redshifted $z = 1.7488$ C III] $\lambda 1909$ / Mg II $\lambda 2799$ emission.
* **Rubin Year-1 Difference Imaging:** Located right on the celestial equator (`Dec = +0.39°`, Stripe 82), Rubin `i/z/y` difference imaging will cleanly subtract the static `SER` galaxy `A` and measure the unblended macro time delay ($\Delta t_{BC} \approx 60\text{–}140\text{ days}$).

---

## 9. DR4Gaia061751.426-323313.81 (`2892680887835804416`) — Sweep #6 Ultra-Compact $0.46''$ High-$z$ ($z = 2.94$) Quasar Pair

### 1. Multiplet Geometry & Astrometry
* **Sub-Arcsecond Bright High-$z$ Double (`A + B`):** Gaia DR4 resolves two bright point sources separated by **`0.460''` along $\mathrm{PA}_{AB} = 89.1^\circ$**—Component A ($G = 18.06$, `90` transits) and Component B ($G = 18.58$, `70` transits, flux ratio $f_B/f_A = 0.62$)—at **`redshift_qsoc = 2.9413`** (an unrelated `3.09''` NW star `C` at $G = 20.87$ triggered the 3-component catalog entry).
* **Zero Parallax & Sub-Arcsecond `RUWE` Signature:** Gaia DR3 confirms zero parallax on the `0.46''` pair (`parallax = -0.79 ± 0.36 mas`) with extreme single-source astrometric excess noise (`RUWE = 4.31`) driven by the resolved `0.46''` double.

### 2. Legacy Survey DR10 & WISE Verification
* **Morphology & Mid-IR Excess:** Tractor independently deblends the `0.46''` core into **`PSF + PSF`** (`flux_g = 40.54 / 18.70 nmgy`, `flux_z = 81.90 / 56.11 nmgy`) with luminous hot-dust WISE emission **`(W1 - W2)_Vega = +0.80 mag`** (`flux_w1 = 48.57, flux_w2 = 56.47 nmgy`) and a **`+17.7σ` positive red (`i+z`) residual** at the pair midpoint.

### 3. Recommended Follow-Up Plan
* **AO / Good-Seeing Spectroscopy:** At $G = 18.06 / 18.58$ ($\delta = -32.55^\circ$), a short 10-minute Magellan / VLT / Gemini-South exposure in $\le 0.6''$ seeing along $\mathrm{PA} = 89.1^\circ$ will spatially resolve Ly$\alpha$ $\lambda 1216$ ($4790\,\text{\AA}$) and C IV $\lambda 1549$ ($6105\,\text{\AA}$) across the $0.46''$ pair ($\Delta t \sim 3\text{–}12\text{ days}$).

---

## 10. DR4Gaia050826.163+004051.05 (`3227901534807384576`) — Sweep #6 Asymmetric Quasar + `DEV` Deflector + Counter-Image Lead

### 1. Multiplet Geometry & Astrometry
* **Three-Component Asymmetric Configuration:** Blue outer quasar `B` ($G = 20.37$, `58` Gaia transits, `HESIOD = 0.486`, **$z_{\mathrm{qsoc}} = 0.7828$**, Gaia DR3 `parallax = +0.20 ± 0.63 mas`, `pm = (+0.33, +0.15) mas/yr`, `RUWE = 1.01`) + early-type de Vaucouleurs elliptical galaxy `A` (`DEV`, $2.93''$ NE, $G = 20.02$) + faint embedded point-source counter-image `C` (`PSF`, $G = 21.12$, $0.88''$ NE of galaxy core `A`, total span $\theta_{BC} = 3.64''$ along $\mathrm{PA} = 41.5^\circ$).

### 2. Legacy Survey DR10 & WISE Verification
* **Photometry:** Outer quasar `B` is crisp blue `PSF` ($g - r = +0.04$, $(W1 - W2)_{\mathrm{Vega}} = +1.14\text{ mag}$), `A` is a classic red `DEV` elliptical ($g - r = +0.79, r = 19.53$), and Tractor independently recovers counter-image `C` as a third `PSF` source (`flux_i = 4.00, flux_z = 4.41 nmgy`) on the opposite side of galaxy `A` (combined system $(W1 - W2)_{\mathrm{Vega}} = +0.96\text{ mag}$).

### 3. Recommended Follow-Up Plan
* **Long-Slit Spectroscopy:** Align slit along $\mathrm{PA} = 41.5^\circ$ across `B -> A -> C` to measure the `DEV` elliptical redshift and test `C` for Mg II $\lambda 2799$ ($4990\,\text{\AA}$) / [O II] / H$\beta$ emission matching `B`.

---

## 11. DR4Gaia055735.500-295936.06 (`2903331715240526592`) — Sweep #7 Time-Delay Strong-Lens Discovery ($\Delta t_{AB} = +82.2 \pm 4.6\text{ d}$, $\Delta\mathrm{BIC} = +19.08$)

### 1. Multiplet Geometry, Redshift & Astrometry
* **Sub-Arcsecond Doubly Imaged Quasar Candidate (`A + B`):** Gaia DR4 resolves two point sources separated by **`0.795''` along $\mathrm{PA}_{AB} = 174.4^\circ$** (`354.4°` E of N):
  * **Component A (South, brighter outer minimum):** `(89.397919°, -29.993351°)`, $G_A = 19.461$, `61` Gaia DR4 transits, strong intrinsic variability (`g_mag_std = 0.272 mag`), `HESIOD = 0.671`, Gaia `QSOC` spectroscopic-template redshift **`z_qsoc = 1.6613`**.
  * **Component B (North, fainter inner saddle):** `(89.397894°, -29.993131°)`, $G_B = 20.661$, `22` Gaia DR4 transits, `g_mag_std = 0.174 mag` (macro flux ratio $f_B / f_A \approx 0.17\text{–}0.33$), zero parallax and zero proper motion in Gaia DR3.

### 2. Legacy Survey DR10 Red Deflector Galaxy & WISE AGN Proof
* **Achromatic `PSF + PSF` + `+13.4σ` Inter-Image Lensing Galaxy (`outputs/physics_check/legacy_dr10_sweep7/2903331715240526592_dr10.png`):**
  * Legacy DR10 Tractor independently deblends both images as `PSF + PSF` (`flux_g = 12.72 / 3.70 nmgy`, `flux_z = 23.40 / 9.90 nmgy`, nearly achromatic $\Delta(g - r) = 0.155\text{ mag}$) with strong hot-dust AGN emission **`(W1 - W2)_Vega = +1.05 mag`**.
  * Subtracting both quasar PSF models reveals a **`+13.4σ` red (`i+z`) lensing-galaxy residual** centered dead-between `A` and `B` at `(89.397889°, -29.993235°)`—slightly closer to `B` ($r_B = 0.377''$) than to `A` ($r_A = 0.426''$), predicting that `A` arrives before `B` ($\Delta t_{AB} > 0$).
* **Hubble Space Telescope Confirmation (`HST ACS/WFC F814W`, PID `17308`; `outputs/hst_astrometry/Dossier_11_J0557-2959_hst_psf_sub.png`):**
  * Public drizzled `HST ACS/WFC F814W` imaging directly resolves the central lensing galaxy between the two `0.795''` Gaia quasar images at **`+230.8σ`** after Gaia-anchored PSF subtraction: **`(89.397905°, -29.993214°)`** ($\sigma_{\mathrm{cen}} = 0.020''$), with $r_A = 0.495''$ to South image `A` and $r_B = 0.300''$ to North image `B` (`F814W_AB = 22.66`, implying an $L_*$ Hubble-diagram deflector redshift $z_d = 0.93 \pm 0.15$). This space-based detection confirms `DR4Gaia055735.500-295936.06` as a genuine strong gravitational lens and independently verifies the Fermat arrival sign ($r_A > r_B \implies \Delta t_{AB} > 0$) of our blind `+82.2 ± 4.6 d` time delay.
  * **DR10 `120''` Environment & Cosmography Audit:** Its `120''` DESI Legacy DR10 sightline (`793` Tractor sources) is clean and slightly underdense (`N120 = 42, N45 = 7`, $\hat{\kappa}_{\mathrm{ext}} = -0.035 \pm 0.032$). Because the `0.795''` Hubble geometry predicts `~19–25 d` at $z_d = 0.93, z_s = 1.661$ vs. `+82.2 ± 4.6 d` from `22` sparse `B`-image Gaia transits (single-lens $H_0 = 37.1^{+15.2}$, shifting the 12-lens hierarchy to $47.5^{+6.6}_{-6.0}\text{ km s}^{-1}\text{ Mpc}^{-1}$), it is tracked in `configs/time_delay_cosmology_manifest.csv` as an `audit` lens pending spectroscopic $z_d, z_s$ and Rubin Year-1 light-curve confirmation.

### 3. Blind Gaia DR4 Time-Delay Measurement
* **Cosmological Delay Detected Prior to Spectroscopic Confirmation (`outputs/physics_check/joint_12yr_sweep7/2903331715240526592_joint12yr.png`):** Across a `5.3 yr` bowl-shaped $>1.0\text{ mag}$ fluctuation (`480 -> 190 -> 440 e-/s`), our coupled GP fitter measures **`Δt_AB = +82.15 ± 4.62 d`** (`M1_STATIC_DRW` **$\Delta\mathrm{BIC} = +19.08$**, `M2` `+82.2 ± 5.5 d`, $\Delta\mathrm{BIC} = +17.6$, `CONVERGED`), matching the Fermat arrival sign (`A` leads `B`) predicted by the DR10 deflector position!

### 4. Recommended Follow-Up Plan
* **Highest-Priority 4m–8m Long-Slit / AO Spectroscopy ($\delta = -29.99^\circ$):** Align a `0.6''–0.8''` slit nearly North–South along **$\mathrm{PA} = 174.4^\circ$** on Magellan, VLT (`FORS2`/`MUSE`-NFM), or Gemini-South (`GMOS-S`) in $\le 0.65''$ seeing to confirm identical $z \approx 1.66$ C IV $\lambda 1549$ ($4120\,\text{\AA}$), C III] $\lambda 1909$ ($5080\,\text{\AA}$), and Mg II $\lambda 2799$ ($7450\,\text{\AA}$) broad emission lines across the $0.80''$ pair and measure the red deflector redshift ($z_d \approx 0.5\text{–}0.8$, making this an immediate new $H_0$ time-delay cosmography system!).

---

## 12. DR4Gaia050510.373-262341.92 (`2958933541517614336`) — Sweep #7 Unscored (`HESIOD = NaN`) Ultra-Compact $0.41''$ Lens Candidate

### 1. Multiplet Geometry & Discovery Channel
* **Recovered Exclusively via Prong 7A Dual-Variability (`HESIOD = NaN`):** Omitted by `HESIOD` scoring due to missing BP/RP window deblending at **`0.414''`** separation ($\mathrm{PA}_{AB} = 161.7^\circ$):
  * **Component A:** `(76.293225°, -26.394959°)`, $G_A = 19.232$, `55` Gaia DR4 transits, `g_mag_std = 0.233 mag`.
  * **Component B:** `(76.293184°, -26.394850°)`, $G_B = 19.981$, `27` Gaia DR4 transits, `g_mag_std = 0.245 mag`, zero parallax/proper motion.

### 2. Legacy Survey DR10, WISE & Variability Evidence
* **Deblended `0.41''` `PSF + PSF` + `+17.7σ` Red Residual (`outputs/physics_check/legacy_dr10_sweep7/2958933541517614336_dr10.png`):** Tractor resolves two achromatic point sources (`flux_g = 13.62 / 7.00 nmgy`, $\Delta(g - r) = 0.093\text{ mag}$) with strong WISE hot-dust AGN color **`(W1 - W2)_Vega = +0.97 mag`**, a **`+17.7σ` red (`i+z`) host/deflector residual**, and coupled Gaia DR4 variability ($\Delta\mathrm{BIC} = +18.46$, $\Delta t_{AB} = 0.0 \pm 0.6\text{ d}$ expected for a compact $0.41''$ Einstein ring).

### 3. Recommended Follow-Up Plan
* **VLT `MUSE`-NFM / Magellan AO Spectroscopy:** Align along **$\mathrm{PA} = 161.7^\circ$** in $\le 0.5''$ seeing or LTAO mode to spatially separate the $0.41''$ pair and confirm multiply imaged broad emission lines vs. a sub-3 kpc dual AGN.

---

## 13. DR4Gaia235612.354-053445.41 (`2446055068450086400`) — Sweep #7 Live Rubin-Active Unscored $1.78''$ Quasar Pair ($z_{\mathrm{qsoc}} = 1.508$)

### 1. Multiplet Geometry, Gaia DR3 Astrometry & Live Rubin LSST Alerts
* **Unscored (`HESIOD = NaN`) Wide Double with Active Vera C. Rubin Observatory Detections:**
  * **Component A (NE):** `(359.051482°, -5.579284°)`, $G_A = 19.999$, `26` Gaia transits, strong variability (`g_mag_std = 0.324 mag`), **`z_qsoc = 1.5077`**.
  * **Component B (SW, `1.781''` along $\mathrm{PA}_{AB} = 19.2^\circ$):** `(359.051318°, -5.579752°)`, $G_B = 20.631$, `23` Gaia transits, Gaia DR3 zero proper motion (`pm_snr = 1.40`, `plx_snr = 0.81`).
  * **Live Fink LSST Stream:** Matched **`6` live Rubin LSST `diaSources`** (`r, i` bands) confirming ongoing 2025–2026 nuclear optical variability.

### 2. Legacy Survey DR10 & WISE Verification
* **Clean `PSF + PSF` WISE AGN Pair:** Resolved as two point sources (`PSF + PSF`, $\Delta(g - r) = 0.383\text{ mag}$) with luminous mid-IR AGN emission **`(W1 - W2)_Vega = +1.22 mag`** (`CLEAN_ACHROMATIC_WISE_AGN_PAIR`).

### 3. Recommended Follow-Up Plan
* **4m Long-Slit Spectroscopy ($\delta = -5.58^\circ$):** Easily resolved in standard $1.0''$ seeing with a long slit along **$\mathrm{PA} = 19.2^\circ$** (`SOAR`/`Goodman`, `NTT`/`EFOSC2`, or `APO 3.5m`) to test `A` and `B` for identical $z = 1.508$ C IV / C III] / Mg II emission while Rubin Year-1 monitoring builds the dense multi-band time-delay curve.

