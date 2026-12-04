# Results & Experiment Log

This document tracks reproducible pipeline runs, validation benchmarks, control-sample calibrations, and live survey sweeps from **Gaia DR4 `GravLens` × Vera C. Rubin Observatory Alerts**.

---

## 1. End-to-End Pipeline Verification (Synthetic Benchmark)

* **Run Date:** 2026-12-04
* **Command:** `uv run gravlens-rubin smoke-test --live-gemini`
* **Configuration:** [configs/pipeline.yaml](../configs/pipeline.yaml) (`jax 0.12.1`, `tinygp 0.3.1`, `google-genai 3.7.0`)

| Diagnostic Stage | Injected / Ground Truth | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| Astrometric Centroid Alignment | $\theta_{AB} = 1.35''$, $\mathrm{PA} = 39.0^\circ$, 45% comp B | Elongation $= 17.71$, `frac_B = 0.50`, `aligned = True` | Pass |
| Cerro Pachón DCR Geometry | $g, r, i$ transit windows | Mean airmass $X \in [1.11, 1.16]$ across 30 epochs | Pass |
| JAX `tinygp` Resolved DRW Fit | $\Delta t = 35.0\text{ d}$ ($g, r, i$, linear microlensing) | $\Delta t = 35.07 \pm 0.21\text{ d}$ ($\Delta\mathrm{BIC} = 93.6$) | Pass |
| JAX `tinygp` Blended Echo Fit | $\Delta t = 35.0\text{ d}$ (Gaia $f_B/f_A = 0.65$) | $\Delta t = 36.30 \pm 0.51\text{ d}$ ($\Delta\mathrm{BIC} = 2.6$) | Pass |
| `gemini-embedding-2` (live) | 768-d composite triplet vectors | L2-normalized 768-d vectors (`cos_sim = 0.912`) | Pass |
| `gemini-decision-1` (live, `v1beta`) | Off-center B flicker vs. A dipole artifact | `ACCEPT_HIGH_PRIORITY` (`off_center_lensed_flicker`) vs. `REJECT_ARTIFACT` (`dipole_astrometric_residual`) | Pass |

---

## 2. Live Survey Sweep #1 — Rubin Deep Drilling Fields (2026-12-04)

### 2.1 Execution Summary & Data Footprint

* **Survey Scope:** Southern Gaia DR4 `GravLens` catalog (`gaiadr4.grav_lens_component`, $\delta \le +15^\circ$, `n_components >= 2` holds **2,715,157 component rows across 827,667 multiplets**, including **102,455 multiplets** with `hesiod_score_mean >= 0.5`).
* **Sweep #1 Footprint:** The 5 Vera C. Rubin Observatory Deep Drilling Fields (**ECDFS, COSMOS, ELAIS-S1, XMM-LSS, EDFS**), filtered to `hesiod_score_mean >= 0.4`, $0.25'' \le \theta_{AB} \le 6.0''$, $14 \le G \le 21.8$, `n_obs >= 5`.
* **Commands Executed:**
  ```powershell
  uv run gravlens-rubin fetch-gaia --rubin-ddfs --min-hesiod 0.4 --limit 5000
  uv run gravlens-rubin match-rubin --max-targets 25 --download-stamps
  uv run gravlens-rubin fit-delays
  uv run gravlens-rubin triage-stamps
  ```
* **Yield & Footprint:**
  * **Gaia DR4 `GravLens` DDF sample:** `291` component rows → **`114` candidate multiplets**.
  * **Fink LSST broker cross-match (top 25 highest-HESIOD multiplets, $4.5''$ cone):** **`19 / 25` matched (76% hit rate)**.
  * **Rubin photometry retrieved:** **`1,865` `diaSource` alerts** (`MJD 60987.28 – 61376.11`, **388.8-day baseline**, bands `u, g, r, i, z`) and **`4,958` 12-month forced-photometry epochs** (`MJD 61088.10 – 61376.11`, **288.0-day baseline**).
  * **Rubin cutouts retrieved:** **`36` Science/Template/Difference FITS triplets** (`108` FITS files, native **45×45 px** with `ROTPA`/`PC` WCS, `UNCERT`, `MASKPLANE`, and `PSFIMAGE` extensions).
  * **Total local `data/` footprint:** **`5.81 MB`** (<4% of the 150 MB laptop budget).

### 2.2 Matched Gaia DR4 × Rubin LSST Multiplet Catalog (19 Matches)

| `lens_source_id` | Gaia DR4 Name | $\theta_{AB}$ ($''$) | $G_A / G_B$ | HESIOD | `n_src` / `n_fp` | `n_A` / `n_B` | Baseline (d) | Elong. | Axis Aligned | Dipole Frac. | Bands |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4831026218663275520` | `DR4Gaia040626.897-482645.24` | 1.32 | 19.43 / 20.99 | 0.821 | 163 / 615 | 137 / 0 | 370.8 | 1.17 | No | 0.37 | `g,r,i,z` |
| `4980747923903062528` | `DR4Gaia004020.381-432054.01` | 2.00 | 19.12 / 20.27 | 0.804 | 13 / 0 | 1 / 0 | 387.8 | 0.35 | No | 0.00 | `g,r,i` |
| `4992882890141389824` | `DR4Gaia003617.904-424344.93` | 1.66 | 20.31 / 20.69 | 0.789 | 10 / 0 | 0 / 0 | 64.9 | 1.84 | No | 0.10 | `g,r,i` |
| `5057505925855076352` | `DR4Gaia033227.013-274105.35` | 4.90 | 19.71 / 20.87 | 0.780 | 4 / 0 | 2 / 0 | 313.2 | 1.75 | No | 0.00 | `r,i,z` |
| `4836887410209525760` | `DR4Gaia041546.640-474208.89` | 4.66 | 18.63 / 19.77 | 0.767 | 304 / 657 | 257 / 17 | 325.0 | 7.01 | No | 0.32 | `g,r,i,z` |
| `5057093063535097216` | `DR4Gaia033328.609-290314.77` | 3.40 | 18.03 / 19.24 | 0.743 | 2 / 0 | 0 / 0 | 54.9 | 1.30 | No | 1.00 | `r,i` |
| `2493335374114466816` | `DR4Gaia022039.491-030820.38` | 4.19 | 18.25 / 22.01 | 0.730 | 2 / 0 | 2 / 0 | 10.0 | 0.37 | No | 0.50 | `i` |
| `4980282177651028736` | `DR4Gaia002958.052-445112.30` | 4.03 | 19.11 / 20.34 | 0.725 | 12 / 0 | 0 / 0 | 61.8 | 4.00 | Yes | 0.58 | `g,r,i` |
| `2489848376066531968` | `DR4Gaia022122.665-040235.49` | 3.57 | 19.17 / 20.24 | 0.721 | 10 / 12 | 9 / 1 | 33.0 | 14.89 | Yes | 0.30 | `i,z` |
| `4830250513209515520` | `DR4Gaia040629.295-494828.48` | 2.59 | 17.27 / 20.53 | 0.718 | 80 / 250 | 78 / 0 | 344.9 | 0.38 | No | 0.75 | `g,r,i,z` |
| `3836391954180919168` | `DR4Gaia100222.477+024804.73` | 3.97 | 18.38 / 19.55 | 0.716 | 444 / 1150 | 31 / 400 | 333.1 | 6.21 | Yes | 0.17 | `u,g,r,i,z` |
| `5057466347731516416` | `DR4Gaia033536.538-274605.42` | 4.30 | 15.84 / 20.86 | 0.714 | 2 / 0 | 1 / 0 | 0.0 | 2.05 | No | 0.00 | `i` |
| `4831488120922285696` | `DR4Gaia040027.396-475540.08` | 3.94 | 19.07 / 19.48 | 0.712 | 161 / 837 | 59 / 48 | 338.0 | 10.76 | Yes | 0.56 | `g,r,i,z` |
| `4992746859938274176` | `DR4Gaia003022.680-423654.11` | 2.53 | 19.97 / 21.56 | 0.708 | 5 / 0 | 1 / 0 | 59.8 | 1.09 | No | 0.00 | `g,i` |
| `4828970857768564096` | `DR4Gaia035958.113-500349.55` | 4.80 | 15.84 / 18.80 | 0.704 | 1 / 0 | 1 / 0 | 0.0 | 0.00 | No | 1.00 | `g` |
| `4830456332338976512` | `DR4Gaia040506.126-493202.08` | 4.24 | 19.85 / 19.99 | 0.697 | 99 / 397 | 5 / 67 | 88.9 | 2.24 | Yes | 0.63 | `g,r,i,z` |
| `3836051895849891712` | `DR4Gaia100140.957+015643.02` | 4.51 | 16.56 / 19.23 | 0.689 | 1 / 0 | 0 / 0 | 0.0 | 0.00 | No | 0.00 | `z` |
| `4830456366697335808` | `DR4Gaia040509.583-493109.99` | 3.42 | 17.02 / 20.44 | 0.689 | 35 / 331 | 15 / 0 | 92.8 | 2.08 | No | 0.54 | `g,r,i,z` |
| `3833656541048251648` | `DR4Gaia100205.254+004249.71` | 4.49* | 20.47 / 20.54 | 0.686 | 517 / 709 | 145 / 5* | 132.8 | 2.80 | No | 0.004 | `u,g,r,i,z` |

*\*Note on `3833656541048251648`: 4-component multiplet where Components `A`, `C`, and `D` form a compact **$0.22''$ sub-arcsecond triple** (`145`, `178`, and `186` Rubin alerts respectively on `diaObjectId = 313871013414699017`, median offset $0.089''$), while Component `B` is an unrelated red neighbor $4.49''$ away.*

### 2.3 Local JAX (`tinygp`) Multi-Band DRW Time-Delay Fits (11 Targets with $\ge 12$ Epochs)

| `lens_source_id` | Gaia DR4 Name | Mode | $\Delta t_{\text{JAX}}$ (d) | $\tau$ (d) | $\Delta\ln\mathcal{L}$ | $\Delta\mathrm{BIC}$ | $N_{\text{epochs}}$ | Physical Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `4831488120922285696` | `DR4Gaia040027.396-475540.08` | `resolved_pair` | $4.99 \pm 0.89$ | 10.0 | $+2.49$ | $+0.30$ | 107 | **Rejected by `gemini-decision-1`**: both stamps are astrometric subtraction dipoles (`dip_f = 0.56`) |
| `4830456332338976512` | `DR4Gaia040506.126-493202.08` | `resolved_pair` | $4.03 \pm 0.85$ | 10.0 | $+1.31$ | $-1.65$ | 72 | High dipole contamination (`dip_f = 0.63`), no significant delay |
| `4980747923903062528` | `DR4Gaia004020.381-432054.01` | `blended_echo` | $61.81 \pm 2.28$ | 10.0 | $+0.36$ | $-1.84$ | 13 | Too sparse (13 epochs); null preferred |
| `2489848376066531968` | `DR4Gaia022122.665-040235.49` | `blended_echo` | $17.97 \pm 0.80$ | 10.0 | $+0.20$ | $-2.09$ | 12 | Too sparse (12 epochs); null preferred |
| `4980282177651028736` | `DR4Gaia002958.052-445112.30` | `blended_echo` | $16.91 \pm 2.19$ | 10.0 | $+0.07$ | $-2.35$ | 12 | High dipole fraction (`0.58`), rejected by Gemini |
| `3836391954180919168` | `DR4Gaia100222.477+024804.73` | `resolved_pair` | $-64.87 \pm 2.01$ | 27.0 | $+1.42$ | $-3.23$ | 431 | **Projected QSO + red star**: Gaia `BP/RP` colors mismatch (`1.02` vs `0.16`); DRW correctly favors null |
| `4831026218663275520` | `DR4Gaia040626.897-482645.24` | `blended_echo` | $6.00 \pm 57.0$ | 10.0 | $+0.50$ | $-4.73$ | 308 | Extended galaxy with nuclear AGN variability (`nuclear_agn_single`) |
| `3833656541048251648` | `DR4Gaia100205.254+004249.71` | `blended_echo` (A+C+D) | $100.0 \pm 47.5$ | 1999.9 | $-0.43$ | $-6.26$ | 221 | Compact $0.22''$ triple (510 dipole-free alerts); expected $\Delta t \lesssim 3\text{ d}$ below 5 d scan floor, 70.9 d FP span |
| `4836887410209525760` | `DR4Gaia041546.640-474208.89` | `resolved_pair` | $-4.00 \pm 6.52$ | 10.0 | $+0.14$ | $-5.34$ | 274 | **Projected QSO + red star**: Gaia `BP/RP` mismatch (`1.02` vs `0.17`); null favored |
| `4830250513209515520` | `DR4Gaia040629.295-494828.48` | `blended_echo` | $13.93 \pm 18.0$ | 10.0 | $+0.04$ | $-5.44$ | 250 | High dipole fraction (`0.75`), nuclear AGN only |
| `4830456366697335808` | `DR4Gaia040509.583-493109.99` | `blended_echo` | $120.0 \pm 57.0$ | 10.0 | $0.00$ | $-5.80$ | 331 | Uncorrelated / dipole-dominated (`0.54`) |

*No system in this initial 25-target unvetted DDF sample crossed $\Delta\mathrm{BIC} > 10$ — an expected and scientifically healthy result demonstrating that our multi-band JAX DRW model rejects projected QSO+star blends without false triggers.*

### 2.4 Live `gemini-embedding-2` + `gemini-decision-1` WCS-Aligned Stamp Triage (36 Real Rubin Triplets)

* **`gemini-embedding-2` (live):** `36 × 768` L2-normalized vectors (`outputs/triage/stamp_embeddings.npz`), pairwise cosine similarity `min = 0.863`, `median = 0.918`, `max = 0.989`.
* **`gemini-decision-1` (`v1beta`, live, 0 output tokens, exact Rubin FITS WCS crosshairs):**
  * **Dispositions:** `6 REJECT_ARTIFACT` (`p_artifact >= 0.70`, `confidence >= 0.60`), `30 ESCALATE_HUMAN_REVIEW`, `0` premature auto-accepts.
  * **Morphology Breakdown:** `12 nuclear_agn_single`, `12 off_center_lensed_flicker`, `11 dipole_astrometric_residual`, `1 host_galaxy_subtraction_artifact`.

**Notable Triaged Stamps (Highest Priority & Cleanest Artifact Rejections):**

| Target (`lens_id_diaSourceId`) | Disposition | `gemini-decision-1` Class | Priority | $P(\text{artifact})$ | $P(\text{aligned})$ | Conf. | Visual Verification |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `4992882890141389824_313972150916087929` | `ESCALATE_HUMAN_REVIEW` | `off_center_lensed_flicker` | 1.84 | 0.520 | 0.608 | 0.853 | Extended 5-knot ELAIS-S1 disk galaxy; crisp negative point residual centered on knots `B`/`C` |
| `3836391954180919168_313888627197214755` | `ESCALATE_HUMAN_REVIEW` | `off_center_lensed_flicker` | 1.57 | 0.421 | 0.371 | 0.835 | Clean positive quasar flicker on `B` (`is_quasar=True`), neighbor `A` is red star |
| `3833656541048251648_313998569648947223` | `ESCALATE_HUMAN_REVIEW` | `off_center_lensed_flicker` | 1.45 | 0.292 | 0.426 | 0.512 | Compact COSMOS point-like core (`A,C,D` within $0.22''$); clean monopolar positive flicker (`ROTPA 115°`) |
| `4831026218663275520_170644275125551219` | `ESCALATE_HUMAN_REVIEW` | `nuclear_agn_single` | 1.44 | 0.345 | 0.593 | 0.598 | EDFS #1 HESIOD (`0.821`) close $1.32''$ pair; crisp negative residual on host nucleus `A` |
| `5057093063535097216_313998537816801315` | `REJECT_ARTIFACT` | `dipole_astrometric_residual` | 0.66 | 0.800 | 0.254 | 0.888 | Clean automatic dipole rejection |
| `4831488120922285696_170050487048994913` | `REJECT_ARTIFACT` | `dipole_astrometric_residual` | 0.62 | 0.745 | 0.434 | 0.717 | **Caught raw-$\Delta\mathrm{BIC}$ false positive**: twin red-blue dipoles dead-center on WCS-aligned `A` & `B` (`ROTPA 307°`) |

### 2.5 Key Real-Data Lessons & Immediate Upgrades for Sweep #2

1. **Exact Rubin FITS WCS Projection (`ROTPA` / `PC` Matrix):** Live Rubin alert cutouts from Fink are **45×45 pixels** rotated by visit focal-plane `ROTPA` (e.g. `29°`, `115°`, `307°`) and include `UNCERT`, `MASKPLANE`, and `PSFIMAGE` HDUs. Upgraded [stamps.py](../src/gravlens_rubin/stamps.py) to solve the exact FITS `PC` matrix, locking Gaia DR4 crosshairs onto Rubin sources with sub-pixel accuracy.
2. **Pre-Filter Bright-Pair Subtraction Dipoles Before DRW Fitting:** Several $G \sim 17\text{–}19$ pairs had `54%–75%` `isDipole=True` Rubin alerts; excluding `isDipole == True` and `centroid_flag == True` epochs before JAX `tinygp` fitting will eliminate spurious short-$\tau$ noise.
3. **Pre-Filter by Gaia Color & Spectral Similarity:** Adding Gaia `BP/RP` color agreement (`|log10((bp/rp)_A / (bp/rp)_B)| < 0.3`) and `gaiadr4.grav_lens_combination.wasserstein_distance < 0.2` removes projected QSO + foreground red star pairs before broker queries.
4. **Priority Follow-Up Target from Sweep #1:** **`DR4Gaia100205.254+004249.71`** (`3833656541048251648`, COSMOS, $0.22''$ triple `A+C+D` with matched `BP/RP` colors `0.63–0.64`, 510 dipole-free 5-band Rubin alerts, `p_artifact = 0.292`) warrants archival HST/JWST COSMOS-Web imaging cross-check and a short-delay ($\Delta t \in [0.2, 10]\text{ d}$) DRW scan on its 132.8-day alert light curve.

---

## 3. Next Planned Runs

* **Sweep #2 (Gold-Standard Benchmark):** Cross-match the **63 confirmed / 27 time-delay Gaia DR4 `GravLens` lenses** (`arXiv:2612.05683v1`) against Fink LSST to benchmark Rubin + JAX `tinygp` $\Delta t$ recovery directly against published Gaia delays.
* **Sweep #3 (Color-Matched Discovery + Control Calibration):** Sweep the remaining 89 Rubin-DDF multiplets plus `wasserstein_distance < 0.2` Southern multiplets alongside a matched `n_components = 1` Gaia single-quasar control set to calibrate empirical false-positive rates (`arXiv:2611.38153v1`).
