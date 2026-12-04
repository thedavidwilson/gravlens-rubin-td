# Research Plan: Confirming Strongly Lensed Quasars & Time Delays (`GravLens` DR4 + Rubin Alerts)

## 1. Scientific Objectives

1. **Confirm unverified Gaia DR4 `GravLens` candidate multiplets** in the Southern sky ($\delta < +15^\circ$) that fell near Gaia's $G \approx 20.7$ photometric limit by leveraging Rubin Observatory's deeper ($r \sim 24.5$) six-band `ugrizy` alert stream and 12-month trailing forced photometry.
2. **Measure cosmological time delays ($\Delta t$)** and flux/microlensing ratios using multi-band Damped Random Walk (DRW) Gaussian Processes implemented locally in **JAX (`tinygp`)** across both spatially resolved pairs ($\theta \gtrsim 1.2''$) and sub-arcsecond blends ($\theta \sim 0.3''\text{–}1.2''$).
3. **Separate true off-center lensed image flickering from subtraction artifacts** by combining space-resolved Gaia DR4 geometry, difference-image centroid-shift projections, Differential Chromatic Refraction (DCR) hygiene (`arXiv:2611.07161v1`), and multimodal AI stamp triage (**`gemini-embedding-2`** + **`gemini-decision-1`**).

---

## 2. Data Footprint & World-Public Access (<150 MB Local Budget)

| Dataset | Source & Schema | Filter Strategy | Est. Local Size |
| :--- | :--- | :--- | :--- |
| **Gaia DR4 `GravLens` Multiplets** | ESA Gaia TAP: `gaiadr4.grav_lens_component`, `grav_lens_combination`, `grav_lens_redshift` | Server-side ADQL: $\delta < +15^\circ$, $2 \le N_{\text{comp}} \le 6$, $0.25'' \le \theta \le 6.0''$ | 10–30 MB (Parquet) |
| **Gaia DR4 Benchmark + Control Sample** | `gaiadr4.grav_lens_component` (63 confirmed + 27 delay lenses) + matched single quasars (`n_components = 1`) | Stratified magnitude/redshift match for observed-control false-positive calibration | 5–10 MB (Parquet) |
| **Rubin `ugrizy` Alerts & Forced Photometry** | Fink LSST API (`/api/v1/conesearch`, `/api/v1/sources`, `/api/v1/fp`) and/or Pitt-Google BigQuery (`pitt-alert-broker.lsst.alerts_v11_1`) | Cone-matched within $4.5''$ of `GravLens` multiplet centers | 20–50 MB (Parquet) |
| **Rubin 30×30 FITS Stamps** | Fink LSST `/api/v1/cutouts` (`Science`, `Template`, `Difference`) | Top 1–3 highest-SNR variable epochs per matched candidate (~15 KB per triplet) | 15–50 MB (FITS + PNG) |

---

## 3. Six-Phase Research Methodology

### Phase 1 — Gaia DR4 `GravLens` Catalog Extraction & Benchmark Split
* Query `gaiadr4.grav_lens_component` joined with `gaiadr4.grav_lens_combination` (for `wasserstein_distance` spectral similarity & `chi2r`) and `gaiadr4.grav_lens_redshift` (for `redshift_qsoc`).
* Group rows by `lens_source_id`, compute pair separations $\theta_{AB}$, position angles $\mathrm{PA}_{AB}$ (East of North), flux ratios $f_B / f_A$, and `hesiod_score_mean`.
* Partition into three cohorts:
  1. **Gold Benchmark**: The confirmed GravLens DR4 strong lenses (especially the 27 with Gaia time delays) inside Rubin's footprint.
  2. **Discovery Sample**: Unconfirmed candidate multiplets (faint secondaries $G_B \gtrsim 19.5$, small separations $\theta \in [0.25'', 3.0'']$, or missing Gaia time-delay confirmation).
  3. **Observed Unlensed Control Sample**: Single Gaia quasars (`n_components = 1` or isolated high-confidence QSOs) matched in $G$-mag and declination, required to calibrate empirical false-positive rates (following `QUELLS`, `arXiv:2611.38153v1`).

### Phase 2 — World-Public Rubin `ugrizy` Alert & Cutout Cross-Match
* **Broker Option A (Zero-Cloud Setup):** Query `https://api.lsst.fink-portal.org/api/v1/conesearch` around each multiplet centroid (`radius = 4.5"`), then pull `diaSource` detections (`/api/v1/sources`), 12-month trailing forced photometry (`/api/v1/fp`), and 30×30 FITS `Science`/`Template`/`Difference` cutouts (`/api/v1/cutouts`).
* **Broker Option B (Bulk Cloud SQL):** Upload the compact `GravLens` coordinate list to BigQuery and execute `scripts/pitt_google_xmatch.sql` against `pitt-alert-broker.lsst.alerts_v11_1` using `healpix9`/`healpix19` clustering to stay comfortably within Google Cloud's 1 TB/month free query tier.
* Retain native LSST difference-image quality fields (`isDipole`, `dipoleAngle`, `dipoleLength`, `dipoleChi2`, `extendedness`, `centroid_flag`, `glint_trail`).

### Phase 3 — Space-Ground Astrometric Centroid-Shift & DCR Diagnostics
* Project all Rubin `diaSource` alert coordinates onto the local tangent plane $(\Delta\alpha^*, \Delta\delta)$ centered on Gaia component A.
* **Axis-Alignment Test:** Compute the variance of alert centroid offsets projected parallel ($\sigma_\parallel^2$) vs. perpendicular ($\sigma_\perp^2$) to the Gaia A–B vector $\hat{u}_{AB}$. Genuine flickering of components A and B produces elongated centroid scatter along $\hat{u}_{AB}$ ($\sigma_\parallel / \sigma_\perp > 1.5$) with bimodal/asymmetric excursions peaking at $(\Delta\alpha^*_B, \Delta\delta_B)$.
* **Differential Chromatic Refraction (DCR) Check (`arXiv:2611.07161v1`):** For every alert epoch at Cerro Pachón ($\phi = -30.2446^\circ$), compute zenith distance $z$, airmass $X \approx \sec z$, and parallactic angle $q$. Fit $\Delta\vec{r}_{\text{alert}} \cdot \hat{e}_{\text{zenith}}$ versus $\tan z$ per band ($u, g, r$).
  * *Why this matters twice:* (1) prevents high-airmass DCR shifts from mimicking an off-center lensed image when $\mathrm{PA}_{AB}$ happens to align with the zenith direction; (2) provides a chromatic quasar emission-line signature that helps separate high-$z$ quasars from foreground stars/galaxies.

### Phase 4 — Multi-Band JAX (`tinygp`) Damped Random Walk Time-Delay Inference
* Model intrinsic quasar variability as a stationary Damped Random Walk (Ornstein-Uhlenbeck process) with kernel:
  $$k_{\text{DRW}}(t_i, t_j) = \sigma^2 \exp\!\left(-\frac{|t_i - t_j|}{\tau}\right)$$
* **Regime 1 — Resolved Multi-Component Pairs ($\theta \gtrsim 1.2''$):** Joint multi-output GP across bands $b \in \{u,g,r,i,z,y\}$ and components $k \in \{A, B\}$ with covariance scaling $\alpha_b$, flux magnification ratio $\mu_b$, shared cosmological time delay $\Delta t_{AB}$, and additive low-order polynomial microlensing drift $m_{B,b}(t)$.
* **Regime 2 — Unresolved / Blended Pairs ($\theta \lesssim 1.2''$):** Exact delayed-mixture DRW kernel informed by Gaia DR4's space-measured flux ratio $f_B / f_A$:
  $$k_{\text{mix}}(\delta t) = (1 + r^2)\, k_{\text{DRW}}(\delta t) + r\, k_{\text{DRW}}(\delta t - \Delta t) + r\, k_{\text{DRW}}(\delta t + \Delta t)$$
  evaluated via `tinygp` + `jax.jit` across a dense $\Delta t \in [-120, +120]$ day profile scan, compared against the single-source $\mathcal{H}_0$ ($r=0$) model via $\Delta\ln\mathcal{L}$ and $\Delta\mathrm{BIC}$.
* **Empirical Calibration:** Run the exact same solver on (a) synthetic injections with realistic LSST cadence/errors and (b) the matched Gaia DR4 single-quasar control sample to compute empirical $p$-values.

### Phase 5 — Google AI Multimodal Cutout Triage (`gemini-embedding-2` + `gemini-decision-1`)
* Render each Rubin 30×30 FITS triplet (`Science` | `Template` | `Difference`) with consistent ZScale/asinh normalization and **overlay exact Gaia DR4 component crosshairs (`A`, `B`, `C`...) plus the $1''$ scale bar and North–East compass**.
* **`gemini-embedding-2` (768-dim auto-normalized multimodal vectors):** Embed composite stamp triplets into a unified vector space to cluster artifact families (dipoles, bad templates, cosmic rays, saturated cores) and rank cosine similarity against confirmed GravLens benchmark stamps.
* **`gemini-decision-1` (`v1beta` Decisions API, 0 output tokens):** Run calibrated parallel atomic checks over each stamp triplet + compact JSON astrometry/dipole metadata:
  * `is_subtraction_artifact` (`noul`)
  * `flicker_aligned_with_gaia_component` (`noul`)
  * `stamp_morphology_class` (`choice`: 6 physical/artifact classes)
  * `lens_confirmation_priority` (`score`: 4-tier ordered rubric)
* **`gemini-4-argon` (Optional Dossier Synthesis):** Generate concise human-readable vetting summaries for top-ranked surviving candidates citing their Gaia DR4 metrics, DCR/centroid tests, $\Delta t$ posterior, and stamp triage probabilities.

### Phase 6 — Validation, Benchmarks & Deliverables
1. **Benchmark Recovery:** Reproduce Gaia DR4 time delays on Southern overlap systems from the 27 published GravLens DR4 time-delay lenses.
2. **Injection-Recovery & Control Calibration:** Measure recovery completeness vs. $\Delta t$, flux ratio $f_B/f_A$, and separation $\theta$, plus empirical false-positive rates on observed single quasars.
3. **Final Catalog Deliverable:** Ranked Parquet/CSV catalog of newly confirmed / high-priority strong-lens candidates and cosmological time-delay estimates, accompanied by diagnostic vetting sheets ready for spectroscopic or high-resolution AO/HST/Euclid follow-up.
